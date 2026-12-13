# train_qwen_reranker.py
import argparse
import gc
import json
import math
import random
import time
from pathlib import Path

import bitsandbytes as bnb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
VERTICALS = ["Goods", "Transport", "Realty", "Services"]
VERTICAL_RU = {
    "Goods": "Товары",
    "Transport": "Транспорт",
    "Realty": "Недвижимость",
    "Services": "Услуги",
}
# Повышающие веса в функции потерь для сложных вертикалей (особенно Services и Realty)
VERTICAL_WEIGHT = {
    "Goods": 1.0,
    "Transport": 1.0,
    "Realty": 1.2,
    "Services": 1.5,
}

SYS_PROMPT = (
    "Ты анализируешь диалог между покупателем и продавцом на Авито. "
    "Нужно выбрать точную строку с итоговой ценой торга, которую предложил покупатель, "
    "либо 0 (NONE), если целевой цены торга в диалоге нет. "
    "Ответь строго одной цифрой - номером правильного варианта."
)


def set_seed(seed: int):
    """Фиксирует генераторы случайных чисел для воспроизводимости."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def format_dialog(payload_str: str) -> str:
    """Преобразует JSON-массив сообщений в читаемый диалог с ролями Покупатель/Продавец."""
    msgs = json.loads(payload_str)
    lines = []
    for m in msgs:
        role = "Продавец" if bool(m.get("side", False)) else "Покупатель"
        text = str(m.get("text") or "").strip()
        lines.append(f"{role}: {text}")
    return "\n".join(lines)


def prune_cands(entry: dict, min_p: float, max_k: int = 5) -> list[tuple[str, float]]:
    """Оставляет кандидатов с вероятностью энкодеров >= min_p (топ-1 сохраняется всегда)."""
    raw = entry["cands"][:max_k]
    kept = [(t, float(p)) for i, (t, p) in enumerate(raw) if float(p) >= min_p or i == 0]
    return kept


def compute_macro_f1(df: pd.DataFrame, pred_map: dict[str, str]) -> tuple[float, dict]:
    """Вычисляет официальную метрику Macro-F1 (Exact Match) по 4 вертикалям."""
    per_v = {}
    f1s = []
    for v in VERTICALS:
        sub = df[df["vertical"] == v]
        yt = sub["target"].values
        yp = np.array([pred_map[cid] for cid in sub["chat_id"].values])
        T = int((yt != "NONE").sum())
        P = int((yp != "NONE").sum())
        C = int(((yt != "NONE") & (yp == yt)).sum())
        prec = C / P if P else 0.0
        rec = C / T if T else 0.0
        f1 = 2 * C / (P + T) if (P + T) else 0.0
        f1s.append(f1)
        per_v[v] = (f1, prec, rec, C, T, P)
    return float(np.mean(f1s)), per_v


def print_f1_block(title: str, macro: float, per_v: dict):
    """Печатает таблицу Macro-F1, Precision, Recall и счётчики C/T (P) по вертикалям."""
    print(f"\n[{title}] Macro-F1: {macro:.5f}")
    for v in VERTICALS:
        f1, prec, rec, C, T, P = per_v[v]
        print(f"  {v:<10} | F1={f1:.5f} | Prec={prec:.4f} | Rec={rec:.4f} | C={C}/{T} (P={P})")


def build_prompt_ids(
    tok,
    im_start_id: int,
    im_end_id: int,
    sys_prefix_ids: list[int],
    sep_ids: list[int],
    vertical: str,
    dialog_ids: list[int],
    cand_texts: list[str],
    max_len: int,
) -> list[int]:
    """
    Собирает последовательность токенов в формате ChatML для Qwen2.5-3B:
    [system + категория] + [диалог (с вырезкой середины при превышении max_len)] + [варианты 0..K + assistant].
    """
    head_ids = sys_prefix_ids + tok.encode(
        f"Категория: {VERTICAL_RU[vertical]}\nДиалог:\n", add_special_tokens=False
    )
    opt_lines = ["\n\nВарианты ответа:\n0: NONE"]
    for i, t in enumerate(cand_texts, 1):
        clean_t = t.replace("\n", " ")
        opt_lines.append(f'{i}: "{clean_t}"')
    opt_lines.append("Номер правильного варианта:")
    tail_ids = (
        tok.encode("\n".join(opt_lines), add_special_tokens=False)
        + [im_end_id]
        + tok.encode("\n", add_special_tokens=False)
        + [im_start_id]
        + tok.encode("assistant\n", add_special_tokens=False)
    )

    # Если диалог не помещается в лимит токенов, сохраняем 30% начала и 70% конца переписки
    budget = max_len - len(head_ids) - len(tail_ids)
    if len(dialog_ids) > budget:
        head_b = max(32, int((budget - len(sep_ids)) * 0.30))
        tail_b = max(64, budget - len(sep_ids) - head_b)
        d_ids = dialog_ids[:head_b] + sep_ids + dialog_ids[-tail_b:]
    else:
        d_ids = dialog_ids

    return head_ids + d_ids + tail_ids


class LoRA4Bit(nn.Module):
    """Адаптер LoRA поверх 4-битного квантованного слоя bitsandbytes NF4."""

    def __init__(self, lin4: bnb.nn.Linear4bit, r: int = 16, alpha: float = 32.0, dropout: float = 0.05):
        super().__init__()
        self.base = lin4
        self.scale = alpha / r
        self.drop = nn.Dropout(dropout)
        self.A = nn.Parameter(torch.empty(r, lin4.in_features, dtype=torch.bfloat16, device="cuda"))
        self.B = nn.Parameter(torch.zeros(lin4.out_features, r, dtype=torch.bfloat16, device="cuda"))
        nn.init.kaiming_uniform_(self.A, a=5**0.5)

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(self.drop(x), self.A), self.B) * self.scale


def load_qwen_4bit_lora(r: int, alpha: float, dropout: float):
    """
    Загружает Qwen2.5-3B с минимальным расходом VRAM (~2.24 ГБ):
    - квантует линейные слои в 4-bit NF4 и подключает LoRA к проекциям attention и MLP;
    - оставляет embed_tokens на CPU;
    - извлекает из lm_head только 6 векторов для токенов цифр '0'..'5'.
    """
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    choice_ids = [tok.encode(str(i), add_special_tokens=False)[0] for i in range(6)]

    full_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, low_cpu_mem_usage=True
    )
    # Сохраняем только строки выходной матрицы, отвечающие за цифры 0..5
    lm_head_choices = full_model.lm_head.weight.detach()[choice_ids].clone().to(
        dtype=torch.bfloat16, device="cuda"
    )
    backbone = full_model.model
    del full_model
    gc.collect()

    target_names = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}

    def quantize_module(mod: nn.Module):
        for name, child in list(mod.named_children()):
            if isinstance(child, nn.Linear):
                lin4 = bnb.nn.Linear4bit(
                    child.in_features,
                    child.out_features,
                    bias=(child.bias is not None),
                    compute_dtype=torch.bfloat16,
                    compress_statistics=True,
                    quant_type="nf4",
                )
                lin4.weight = bnb.nn.Params4bit(
                    child.weight.data, requires_grad=False, compress_statistics=True, quant_type="nf4"
                )
                if child.bias is not None:
                    lin4.bias = nn.Parameter(child.bias.data.to(torch.bfloat16), requires_grad=False)
                lin4.to("cuda")
                if name in target_names:
                    setattr(mod, name, LoRA4Bit(lin4, r=r, alpha=alpha, dropout=dropout))
                else:
                    setattr(mod, name, lin4)
                del child
            else:
                quantize_module(child)

    # Таблицу эмбеддингов держим в RAM, чтобы сэкономить ~700 МБ видеопамяти
    embed_cpu = backbone.embed_tokens
    embed_cpu.weight.requires_grad_(False)
    backbone.norm.to("cuda")
    backbone.norm.weight.requires_grad_(False)
    if hasattr(backbone, "rotary_emb"):
        backbone.rotary_emb.to("cuda")

    for layer in backbone.layers:
        quantize_module(layer)
        layer.to("cuda")
        for n, p in layer.named_parameters():
            if not (n.endswith(".A") or n.endswith(".B")):
                p.requires_grad_(False)

    gc.collect()
    torch.cuda.empty_cache()

    backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    backbone.config.use_cache = False
    return tok, backbone, embed_cpu, lm_head_choices


def make_dynamic_batches(items: list[dict], max_tokens: int, max_bsz: int, shuffle: bool) -> list[list[dict]]:
    """Группирует примеры близкой длины в батчи с ограничением по общему числу токенов max_tokens."""
    if shuffle:
        keyed = [(it["est_len"] + random.randint(-24, 24), idx, it) for idx, it in enumerate(items)]
        keyed.sort(key=lambda x: x[0])
        ordered = [x[2] for x in keyed]
    else:
        ordered = sorted(items, key=lambda x: x["est_len"])

    batches = []
    cur = []
    cur_max = 0
    for it in ordered:
        new_max = max(cur_max, it["est_len"])
        if cur and (len(cur) >= max_bsz or new_max * (len(cur) + 1) > max_tokens):
            batches.append(cur)
            cur = [it]
            cur_max = it["est_len"]
        else:
            cur.append(it)
            cur_max = new_max
    if cur:
        batches.append(cur)
    if shuffle:
        random.shuffle(batches)
    return batches


def collate_ids(seqs: list[list[int]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Дополняет последовательности в батче паддингом справа и возвращает индексы последних токенов."""
    max_l = max(len(s) for s in seqs)
    bsz = len(seqs)
    ids = torch.full((bsz, max_l), pad_id, dtype=torch.long)
    mask = torch.zeros((bsz, max_l), dtype=torch.long)
    last_idx = torch.zeros(bsz, dtype=torch.long)
    for i, s in enumerate(seqs):
        n = len(s)
        ids[i, :n] = torch.tensor(s, dtype=torch.long)
        mask[i, :n] = 1
        last_idx[i] = n - 1
    return ids, mask, last_idx


@torch.no_grad()
def predict_qwen_probs(
    items: list[dict],
    tok,
    im_start_id: int,
    im_end_id: int,
    sys_prefix_ids: list[int],
    sep_ids: list[int],
    pad_id: int,
    backbone,
    embed_cpu,
    lm_head_choices,
    max_len: int,
    eval_max_tokens: int,
    eval_max_bsz: int,
    tta: bool = False,
) -> dict[str, dict]:
    """
    Вычисляет вероятности класса NONE и каждого кандидата цены через логиты токенов '0'..'5'.
    При tta=True выполняет 2x Test-Time Augmentation: прогоняет прямой и обратный порядок
    кандидатов и усредняет полученные вероятности для устранения позиционного смещения.
    """
    backbone.eval()
    reqs = []
    for it in items:
        cands = it["cand_texts"]
        reqs.append((it["chat_id"], cands, it["vertical"], it["dialog_ids"], it["est_len"]))
        if tta and len(cands) >= 2:
            reqs.append((it["chat_id"], list(reversed(cands)), it["vertical"], it["dialog_ids"], it["est_len"]))

    reqs.sort(key=lambda x: x[4])
    acc = {}  # chat_id -> {"p_none": сумма, "cands": {текст: сумма}, "n": число прогонов}

    i = 0
    while i < len(reqs):
        batch = []
        b_max = 0
        while i < len(reqs):
            est = reqs[i][4]
            nm = max(b_max, est)
            if batch and (len(batch) >= eval_max_bsz or nm * (len(batch) + 1) > eval_max_tokens):
                break
            batch.append(reqs[i])
            b_max = nm
            i += 1

        seqs = []
        valid_mask = torch.zeros((len(batch), 6), dtype=torch.bool, device="cuda")
        for bi, (cid, cands, vert, d_ids, _) in enumerate(batch):
            seqs.append(
                build_prompt_ids(tok, im_start_id, im_end_id, sys_prefix_ids, sep_ids, vert, d_ids, cands, max_len)
            )
            valid_mask[bi, : len(cands) + 1] = True

        ids_cpu, mask_cpu, last_idx_cpu = collate_ids(seqs, pad_id)
        emb = embed_cpu(ids_cpu).to("cuda", non_blocking=True)
        attn_mask = mask_cpu.to("cuda", non_blocking=True)
        last_idx = last_idx_cpu.to("cuda", non_blocking=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = backbone(inputs_embeds=emb, attention_mask=attn_mask).last_hidden_state
            h_last = h[torch.arange(len(batch), device="cuda"), last_idx, :]
            logits = F.linear(h_last, lm_head_choices).float()
            # Маскируем номера вариантов, которых нет в данном диалоге
            logits = logits.masked_fill(~valid_mask, -1e9)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()

        for bi, (cid, cands, _, _, _) in enumerate(batch):
            if cid not in acc:
                acc[cid] = {"p_none": 0.0, "cands": {t: 0.0 for t in cands}, "n": 0}
            acc[cid]["p_none"] += float(probs[bi, 0])
            for ci, t in enumerate(cands):
                acc[cid]["cands"][t] += float(probs[bi, ci + 1])
            acc[cid]["n"] += 1

    out = {}
    for cid, d in acc.items():
        n = d["n"]
        p_none = d["p_none"] / n
        cands = sorted([(t, p / n) for t, p in d["cands"].items()], key=lambda x: x[1], reverse=True)
        out[cid] = {"p_none": round(p_none, 6), "cands": [[t, round(p, 6)] for t, p in cands]}
    return out


def eval_with_blend(df: pd.DataFrame, enc_dict: dict, qwen_dict: dict, alphas: list[float]) -> dict[float, tuple[float, dict]]:
    """Быстрая оценка Macro-F1 при смешивании энкодеров и текущего фолда Qwen на сетке весов alpha."""
    results = {}
    for alpha in alphas:
        pred_map = {}
        for cid in df["chat_id"].values:
            e = enc_dict[cid]
            if cid not in qwen_dict:
                cands = e["cands"]
                pred_map[cid] = cands[0][0] if (cands and cands[0][1] >= e["p_none"]) else "NONE"
            else:
                q = qwen_dict[cid]
                p_none = (1.0 - alpha) * e["p_none"] + alpha * q["p_none"]
                e_map = dict(e["cands"])
                q_map = dict(q["cands"])
                best_t, best_p = "NONE", p_none
                for t in set(e_map.keys()) | set(q_map.keys()):
                    p = (1.0 - alpha) * e_map.get(t, 0.0) + alpha * q_map.get(t, 0.0)
                    if p > best_p:
                        best_p, best_t = p, t
                pred_map[cid] = best_t
        results[alpha] = compute_macro_f1(df, pred_map)
    return results


def save_lora(backbone: nn.Module, path: Path):
    """Атомарно сохраняет на диск только обучаемые веса LoRA-адаптеров."""
    sd = {n: p.detach().cpu() for n, p in backbone.named_parameters() if p.requires_grad}
    tmp = path.with_suffix(".tmp")
    torch.save(sd, tmp)
    tmp.replace(path)


def load_lora(backbone: nn.Module, path: Path):
    """Загружает сохранённые веса LoRA-адаптеров обратно в 4-битную модель."""
    sd = torch.load(path, map_location="cpu", weights_only=True)
    pmap = dict(backbone.named_parameters())
    for n, t in sd.items():
        pmap[n].data.copy_(t.to(pmap[n].device, dtype=pmap[n].dtype))


def main():
    ap = argparse.ArgumentParser(description="Обучение и 2x TTA инференс Qwen2.5-3B реранкера (QLoRA)")
    ap.add_argument("--fold", type=int, required=True, help="Номер фолда (0..4)")
    ap.add_argument("--out_dir", type=str, required=True, help="Директория для сохранения весов и JSON-предсказаний")
    ap.add_argument("--hard_thr", type=float, default=0.995, help="Порог max_p для отбора сложных диалогов")
    ap.add_argument("--min_cand_p", type=float, default=0.0002, help="Минимальная вероятность кандидата от энкодеров")
    ap.add_argument("--max_len", type=int, default=1024, help="Максимальная длина промпта в токенах")
    ap.add_argument("--max_tokens", type=int, default=1024, help="Бюджет токенов на один микробатч при обучении")
    ap.add_argument("--max_bsz", type=int, default=4, help="Максимальный размер микробатча при обучении")
    ap.add_argument("--target_batch_size", type=int, default=16, help="Эффективный размер батча (аккумуляция градиентов)")
    ap.add_argument("--epochs", type=int, default=2, help="Число эпох обучения")
    ap.add_argument("--lr", type=float, default=1e-4, help="Learning rate для LoRA-параметров")
    ap.add_argument("--lora_r", type=int, default=16, help="Ранг LoRA-адаптеров")
    ap.add_argument("--lora_alpha", type=float, default=32.0, help="Масштабирующий коэффициент LoRA alpha")
    ap.add_argument("--seed", type=int, default=42, help="Базовый random seed")
    args = ap.parse_args()

    set_seed(args.seed + args.fold)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv("train_folds.csv", dtype=str, keep_default_na=False)
    val_df = pd.read_csv("val.csv", dtype=str, keep_default_na=False)
    test_df = pd.read_csv("test.csv", dtype=str, keep_default_na=False)

    oof_enc = json.loads(Path("rerank_data/oof_blended.json").read_text(encoding="utf-8"))
    val_enc = json.loads(Path("rerank_data/val_blended.json").read_text(encoding="utf-8"))
    test_enc = json.loads(Path("rerank_data/test_blended.json").read_text(encoding="utf-8"))

    t0 = time.time()
    tok, backbone, embed_cpu, lm_head_choices = load_qwen_4bit_lora(args.lora_r, args.lora_alpha, dropout=0.05)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    im_start_id = tok.convert_tokens_to_ids("<|im_start|>")
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    sys_prefix_ids = (
        [im_start_id]
        + tok.encode("system\n" + SYS_PROMPT, add_special_tokens=False)
        + [im_end_id]
        + tok.encode("\n", add_special_tokens=False)
        + [im_start_id]
        + tok.encode("user\n", add_special_tokens=False)
    )
    sep_ids = tok.encode("\n...[часть диалога пропущена]...\n", add_special_tokens=False)

    trainable_params = [p for p in backbone.parameters() if p.requires_grad]
    print(
        f"Загружена Qwen2.5-3B NF4+LoRA за {time.time()-t0:.1f}с | "
        f"Обучаемых параметров: {sum(p.numel() for p in trainable_params)/1e6:.2f}M | "
        f"Базовая VRAM: {torch.cuda.memory_allocated()/1e9:.2f} ГБ"
    )

    def build_items(df: pd.DataFrame, enc: dict, is_train: bool) -> list[dict]:
        """Отбирает сложные диалоги (max_p < hard_thr) и токенизирует переписки."""
        items = []
        skipped_not_in_cands = 0
        for r in df.itertuples(index=False):
            e = enc[r.chat_id]
            if e["max_p"] >= args.hard_thr:
                continue
            cands = prune_cands(e, args.min_cand_p, max_k=5)
            cand_texts = [t for t, _ in cands]
            if not cand_texts:
                continue
            target = getattr(r, "target", None)
            # При обучении пропускаем примеры, где эталонной цены вообще нет в пуле кандидатов
            if is_train and target != "NONE" and target not in cand_texts:
                skipped_not_in_cands += 1
                continue
            d_ids = tok.encode(format_dialog(r.payload), add_special_tokens=False)
            est_len = min(args.max_len, len(sys_prefix_ids) + len(d_ids) + 45 + 10 * len(cand_texts))
            items.append(
                {
                    "chat_id": r.chat_id,
                    "vertical": r.vertical,
                    "dialog_ids": d_ids,
                    "cand_texts": cand_texts,
                    "target": target,
                    "est_len": est_len,
                }
            )
        if is_train:
            print(f"Обучающих сложных примеров: {len(items)} (пропущено без эталона в пуле: {skipped_not_in_cands})")
        return items

    tr_df = train_df[train_df["fold"] != str(args.fold)].reset_index(drop=True)
    va_df = train_df[train_df["fold"] == str(args.fold)].reset_index(drop=True)

    tr_items = build_items(tr_df, oof_enc, is_train=True)
    va_items = build_items(va_df, oof_enc, is_train=False)
    val_items = build_items(val_df, val_enc, is_train=False)
    test_items = build_items(test_df, test_enc, is_train=False)
    print(f"Сложных диалогов для оценки -> OOF фолд {args.fold}: {len(va_items)} | val.csv: {len(val_items)} | test.csv: {len(test_items)}")

    # Бейзлайн первого этапа (только 10 энкодеров) на текущем OOF-фолде
    base_res = eval_with_blend(va_df, oof_enc, {}, [0.0])[0.0]
    print_f1_block(f"Бейзлайн энкодеров на OOF (фолд {args.fold})", base_res[0], base_res[1])

    # Контрольная Zero-Shot проверка до начала обучения (эпоха 0.0)
    zs_oof = predict_qwen_probs(
        va_items, tok, im_start_id, im_end_id, sys_prefix_ids, sep_ids, pad_id,
        backbone, embed_cpu, lm_head_choices, args.max_len, 2048, 8, tta=False
    )
    zs_res = eval_with_blend(va_df, oof_enc, zs_oof, [0.5, 1.0])
    print(f"[Эпоха 0.0 Zero-Shot] Только Qwen={zs_res[1.0][0]:.5f} | Бленд(0.5)={zs_res[0.5][0]:.5f} (бейзлайн={base_res[0]:.5f})")

    opt = bnb.optim.AdamW8bit(trainable_params, lr=args.lr, weight_decay=0.01)
    est_steps = max(1, int(math.ceil(len(tr_items) / args.target_batch_size)) * args.epochs)
    warmup_steps = max(10, int(0.06 * est_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = min(1.0, (step - warmup_steps) / max(1, est_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    best_score = -1.0
    best_path = out_dir / "best_lora.pt"
    global_step = 0

    def run_mid_eval(tag: str):
        nonlocal best_score
        q_oof = predict_qwen_probs(
            va_items, tok, im_start_id, im_end_id, sys_prefix_ids, sep_ids, pad_id,
            backbone, embed_cpu, lm_head_choices, args.max_len, 2048, 8, tta=False
        )
        res = eval_with_blend(va_df, oof_enc, q_oof, [0.3, 0.4, 0.5, 0.6, 0.7, 1.0])
        line = " | ".join(f"a={a:.1f}:{res[a][0]:.5f}" for a in [0.3, 0.4, 0.5, 0.6, 0.7, 1.0])
        print(f"\n[{tag}] OOF фолд {args.fold} -> {line}")
        # Отбираем лучший чекпоинт по устойчивому плато бленда при alpha in {0.3, 0.4, 0.5}
        score = (res[0.3][0] + res[0.4][0] + res[0.5][0]) / 3.0
        print_f1_block(f"{tag} Бленд(0.5)", res[0.5][0], res[0.5][1])
        if score > best_score:
            best_score = score
            save_lora(backbone, best_path)
            print(f"  -> Сохранён новый лучший чекпоинт (плато={best_score:.5f}, прирост к энкодерам: {best_score - base_res[0]:+.5f})")
        backbone.train()
        torch.cuda.empty_cache()

    for ep in range(1, args.epochs + 1):
        backbone.train()
        batches = make_dynamic_batches(tr_items, args.max_tokens, args.max_bsz, shuffle=True)
        mid_idx = len(batches) // 2
        opt.zero_grad(set_to_none=True)
        acc_samples = 0
        run_loss = 0.0
        n_logged = 0

        pbar = tqdm(enumerate(batches, 1), total=len(batches), desc=f"Эпоха {ep}/{args.epochs}")
        for bi, batch in pbar:
            seqs = []
            targets = []
            weights = []
            valid_mask = torch.zeros((len(batch), 6), dtype=torch.bool, device="cuda")

            for idx_b, it in enumerate(batch):
                # Перемешиваем порядок кандидатов, чтобы модель не училась опираться на номер позиции
                cands = list(it["cand_texts"])
                random.shuffle(cands)
                seqs.append(
                    build_prompt_ids(
                        tok, im_start_id, im_end_id, sys_prefix_ids, sep_ids,
                        it["vertical"], it["dialog_ids"], cands, args.max_len
                    )
                )
                valid_mask[idx_b, : len(cands) + 1] = True
                tgt = 0 if it["target"] == "NONE" else (cands.index(it["target"]) + 1)
                targets.append(tgt)
                weights.append(VERTICAL_WEIGHT[it["vertical"]])

            ids_cpu, mask_cpu, last_idx_cpu = collate_ids(seqs, pad_id)
            emb = embed_cpu(ids_cpu).to("cuda", non_blocking=True).requires_grad_(True)
            attn_mask = mask_cpu.to("cuda", non_blocking=True)
            last_idx = last_idx_cpu.to("cuda", non_blocking=True)
            y = torch.tensor(targets, dtype=torch.long, device="cuda")
            w = torch.tensor(weights, dtype=torch.float32, device="cuda")

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = backbone(inputs_embeds=emb, attention_mask=attn_mask).last_hidden_state
                h_last = h[torch.arange(len(batch), device="cuda"), last_idx, :]
                logits = F.linear(h_last, lm_head_choices).float()
                logits = logits.masked_fill(~valid_mask, -1e9)
                loss_vec = F.cross_entropy(logits, y, reduction="none") * w
                loss = loss_vec.sum() / args.target_batch_size

            loss.backward()
            acc_samples += len(batch)
            run_loss += float(loss_vec.mean().item())
            n_logged += 1

            # Шаг оптимизатора после накопления target_batch_size примеров
            if acc_samples >= args.target_batch_size or bi == len(batches):
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1
                acc_samples = 0

            pbar.set_postfix(bsz=len(batch), loss=f"{run_loss/n_logged:.4f}", lr=f"{sched.get_last_lr()[0]:.1e}")

            if bi == mid_idx:
                run_mid_eval(f"Эпоха {ep - 0.5:.1f}")

        run_mid_eval(f"Эпоха {ep:.1f}")

    # Загружаем лучший чекпоинт и запускаем финальный 2x TTA инференс на OOF, val.csv и test.csv
    print(f"\nЗагрузка лучшего чекпоинта (плато={best_score:.5f}) для 2x TTA инференса...")
    load_lora(backbone, best_path)
    torch.cuda.empty_cache()

    oof_tta = predict_qwen_probs(
        va_items, tok, im_start_id, im_end_id, sys_prefix_ids, sep_ids, pad_id,
        backbone, embed_cpu, lm_head_choices, args.max_len, 2048, 8, tta=True
    )
    val_tta = predict_qwen_probs(
        val_items, tok, im_start_id, im_end_id, sys_prefix_ids, sep_ids, pad_id,
        backbone, embed_cpu, lm_head_choices, args.max_len, 2048, 8, tta=True
    )
    test_tta = predict_qwen_probs(
        test_items, tok, im_start_id, im_end_id, sys_prefix_ids, sep_ids, pad_id,
        backbone, embed_cpu, lm_head_choices, args.max_len, 2048, 8, tta=True
    )

    (out_dir / "oof_qwen.json").write_text(json.dumps(oof_tta, ensure_ascii=False), encoding="utf-8")
    (out_dir / "val_qwen.json").write_text(json.dumps(val_tta, ensure_ascii=False), encoding="utf-8")
    (out_dir / "test_qwen.json").write_text(json.dumps(test_tta, ensure_ascii=False), encoding="utf-8")

    # Итоговый отчёт после 2x TTA на OOF-фолде и отложенной выборке val.csv
    oof_final = eval_with_blend(va_df, oof_enc, oof_tta, [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 1.0])
    print("\n=== ИТОГОВЫЙ 2x TTA на OOF (фолд", args.fold, ") ===")
    for a, (m, _) in oof_final.items():
        print(f"  alpha={a:.1f} -> Macro-F1={m:.5f} ({m - oof_final[0.0][0]:+.5f})")
    print_f1_block("OOF фолд 2xTTA Бленд(0.5)", oof_final[0.5][0], oof_final[0.5][1])

    val_final = eval_with_blend(val_df, val_enc, val_tta, [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 1.0])
    print("\n=== ИТОГОВЫЙ 2x TTA на отложенном val.csv (10 энкодеров + Qwen фолд", args.fold, ") ===")
    for a, (m, _) in val_final.items():
        print(f"  alpha={a:.1f} -> Macro-F1={m:.5f} ({m - val_final[0.0][0]:+.5f})")
    print_f1_block("Отложенный val.csv 2xTTA Бленд(0.5)", val_final[0.5][0], val_final[0.5][1])
    print(f"\nПиковая VRAM: {torch.cuda.max_memory_allocated()/1e9:.2f} ГБ | Общее время: {(time.time()-t0)/60:.1f} мин")


if __name__ == "__main__":
    main()