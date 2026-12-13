# train_span_v2.py
import argparse
import bisect
import json
import math
import os
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from transformers import AutoConfig, AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup
from transformers import PreTrainedModel

# Отключаем внешние fused-ядра, чтобы избежать конфликтов с кастомным LoRA и gradient checkpointing
PreTrainedModel.set_use_kernels = lambda self, *a, **kw: None

from metrics import VERTICALS, compute_metrics, print_metrics
from prepare_data import VERTICAL_RU, build_dialog, find_clean_char_matches, get_clean_offset

# Веса вертикалей в функции потерь: усиливаем вклад малочисленных и сложных категорий (Services, Realty)
VERTICAL_LOSS_WEIGHTS = {
    "Goods": 1.0,
    "Transport": 0.9,
    "Realty": 1.2,
    "Services": 1.35,
}

# регулярка для поиска Unicode-последовательностей (эмодзи)
UNICODE_ESC_RE = re.compile(r"(?:\\u[0-9a-fA-F]{4})+")


def seed_everything(seed: int) -> None:
    """Фиксирует генераторы случайных чисел для воспроизводимости."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def clean_escaped_emoji(raw: str) -> tuple[str, list[int], list[int]]:
    """
    Заменяет ASCII-последовательности вида \\uD83E\\uDD1D на ' 🤝 ',
    возвращая (norm_text, norm_to_raw_start, norm_to_raw_end).
    Для вставленных синтетических символов в картах координат ставится -1,
    чтобы после токенизации точно вернуться к исходным индексам raw_dialog.
    """
    out_chars: list[str] = []
    r_start: list[int] = []
    r_end: list[int] = []
    last = 0

    for m in UNICODE_ESC_RE.finditer(raw):
        # Копируем обычный текст до эмодзи
        for idx in range(last, m.start()):
            out_chars.append(raw[idx])
            r_start.append(idx)
            r_end.append(idx + 1)
        try:
            decoded = m.group(0).encode("ascii").decode("unicode_escape")
            decoded = decoded.encode("utf-16", "surrogatepass").decode("utf-16", errors="ignore")
        except Exception:
            decoded = ""
        rep = f" {decoded} " if decoded.strip() else " "
        for ch in rep:
            out_chars.append(ch)
            r_start.append(-1)
            r_end.append(-1)
        last = m.end()

    # Дописываем остаток строки после последнего эмодзи
    for idx in range(last, len(raw)):
        out_chars.append(raw[idx])
        r_start.append(idx)
        r_end.append(idx + 1)

    return "".join(out_chars), r_start, r_end


def prepare_examples(
    df: pd.DataFrame, tokenizer, max_length: int = 512,
    stride: int = 128, max_span_width: int = 16, is_test: bool = False) -> list[dict]:
    
    """
    Нарезает диалоги на перекрывающиеся окна (chunks), привязывает bfe токены
    к ролям и репликам покупателя и размечает индексы эталонных спанов
    """
    examples = []

    for row in tqdm(df.itertuples(index=False), total=len(df), desc="Токенизация"):
        
        chat_id = str(row.chat_id)
        vertical = str(row.vertical)
        target = "NONE" if is_test else str(row.target)
        header = f"Категория: {VERTICAL_RU[vertical]}"

        # подготавливаем текст и ищем эталон в оригинале 
        # перед обработкой токенизатора
        raw_dialog, msg_spans, buyer_body_spans = build_dialog(row.payload)
        char_matches = []
        if not is_test and target != "NONE":
            char_matches = find_clean_char_matches(target, raw_dialog, buyer_body_spans)
        norm_dialog, r_start, r_end = clean_escaped_emoji(raw_dialog)
        
        msg_starts = [s for s, _, _ in msg_spans]
        buyer_starts = [s for s, _, _ in buyer_body_spans]

        # Заголовок (first) фиксируем в каждом окне, 
        # переписку (second) режем скользящим окном
        enc = tokenizer(
            header,
            norm_dialog,
            max_length=max_length,
            stride=stride,
            truncation="only_second",
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
        )

        for c_idx in range(len(enc["input_ids"])):
            input_ids = enc["input_ids"][c_idx]
            attention_mask = enc["attention_mask"][c_idx]
            seq_ids = enc.sequence_ids(c_idx)
            offsets = enc["offset_mapping"][c_idx]
            seq_len = len(input_ids)

            token_side = [0] * seq_len       # 0 - служебные, 1 - покупатель, 2 - продавец
            token_msg_id = [-1] * seq_len    # индекс реплики покупателя (или -1 для остальных токенов)
            clean_offsets = [(0, 0)] * seq_len

            start_to_tok = {}
            end_to_tok = {}

            for t_idx, (sid, (s, e)) in enumerate(zip(seq_ids, offsets)):
                
                # нас интересуют только токены самой переписки
                # то есть sequence_id == 1
                if sid != 1 or s >= e:
                    continue

                # избавляем от пробелов по бокам
                cs, ce = get_clean_offset(norm_dialog, s, e)
                
                while cs < ce and r_start[cs] < 0:
                    cs += 1
                while ce > cs and r_end[ce - 1] < 0:
                    ce -= 1
                if cs >= ce:
                    continue

                raw_cs = r_start[cs]
                raw_ce = r_end[ce - 1]
                if raw_cs >= raw_ce:
                    continue

                clean_offsets[t_idx] = (raw_cs, raw_ce)

                # Определяем, какой реплике и какой стороне принадлежит токен
                m_pos = bisect.bisect_right(msg_starts, raw_cs) - 1
                if m_pos >= 0 and msg_spans[m_pos][0] <= raw_cs and raw_ce <= msg_spans[m_pos][1]:
                    token_side[t_idx] = msg_spans[m_pos][2] ## записываем код роли

                # Если токен внутри тела реплики покупателя - запоминаем границы для поиска спанов
                if buyer_starts:
                    b_pos = bisect.bisect_right(buyer_starts, raw_cs) - 1
                    if b_pos >= 0 and buyer_body_spans[b_pos][0] <= raw_cs and raw_ce <= buyer_body_spans[b_pos][1]:
                        msg_id = buyer_body_spans[b_pos][2]
                        token_msg_id[t_idx] = msg_id
                        start_to_tok.setdefault((msg_id, raw_cs), t_idx)
                        end_to_tok[(msg_id, raw_ce)] = t_idx

            # Индекс 0 зарезервирован под класс NONE; спаны кодируются как 1 + ti * max_span_width + w
            gold_indices = [0]
            has_price = 0.0
            if not is_test and char_matches:
                found = []
                
                for cs, ce, msg_id in char_matches:
                    ti = start_to_tok.get((msg_id, cs))
                    tj = end_to_tok.get((msg_id, ce))
                    if ti is not None and tj is not None:
                        w = tj - ti
                        if 0 <= w < max_span_width:
                            found.append(1 + ti * max_span_width + w)
                if found:
                    gold_indices = sorted(set(found))
                    has_price = 1.0

            examples.append(
                {
                    "chat_id": chat_id,
                    "vertical": vertical,
                    "dialog_text": raw_dialog,
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "token_side": token_side,
                    "token_msg_id": token_msg_id,
                    "clean_offsets": clean_offsets,
                    "gold_indices": gold_indices,
                    "has_price": has_price,
                    "loss_weight": VERTICAL_LOSS_WEIGHTS.get(vertical, 1.0),
                }
            )
    return examples


class SpanDataset(Dataset):
    """Простая обёртка списка подготовленных окон под PyTorch DataLoader."""

    def __init__(self, examples: list[dict]):
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict:
        return self.examples[idx]


class SpanCollator:
    """Выравнивает тензоры в батче до ближайшей длины, кратной 8 (для эффективности Tensor Cores)."""

    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, batch: list[dict]) -> dict:
        max_len = max(len(x["input_ids"]) for x in batch)
        max_len = ((max_len + 7) // 8) * 8

        bsz = len(batch)
        input_ids = torch.full((bsz, max_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        token_side = torch.zeros((bsz, max_len), dtype=torch.long)
        token_msg_id = torch.full((bsz, max_len), -1, dtype=torch.long)

        for i, x in enumerate(batch):
            l = len(x["input_ids"])
            input_ids[i, :l] = torch.tensor(x["input_ids"], dtype=torch.long)
            attention_mask[i, :l] = torch.tensor(x["attention_mask"], dtype=torch.long)
            token_side[i, :l] = torch.tensor(x["token_side"], dtype=torch.long)
            token_msg_id[i, :l] = torch.tensor(x["token_msg_id"], dtype=torch.long)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_side": token_side,
            "token_msg_id": token_msg_id,
            "gold_indices": [x["gold_indices"] for x in batch],
            "has_price": torch.tensor([x["has_price"] for x in batch], dtype=torch.float32),
            "loss_weight": torch.tensor([x["loss_weight"] for x in batch], dtype=torch.float32),
            "meta": [
                {
                    "chat_id": x["chat_id"],
                    "dialog_text": x["dialog_text"],
                    "clean_offsets": x["clean_offsets"],
                }
                for x in batch
            ],
        }


class TokenBudgetBatchSampler:
    """Динамически пакует чанки схожей длины в батчи до max_tokens и max_batch_size, сокращая padding."""

    def __init__(
        self,
        lengths: list[int],
        max_tokens: int = 2048,
        max_batch_size: int = 24,
        shuffle: bool = True,
        seed: int = 42,
    ):
        self.lengths = lengths
        self.max_tokens = max_tokens
        self.max_batch_size = max_batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0
        self._batches = self._build_batches(0)

    def _build_batches(self, ep: int) -> list[list[int]]:
        rng = random.Random(self.seed + ep)
        indices = list(range(len(self.lengths)))
        if self.shuffle:
            # Сортируем по длине с небольшим шумом, чтобы батчи оставались разнообразными между эпохами
            indices.sort(key=lambda i: self.lengths[i] + rng.uniform(-12, 12))
        else:
            indices.sort(key=lambda i: self.lengths[i])

        batches: list[list[int]] = []
        cur: list[int] = []
        cur_max = 0
        for idx in indices:
            l = self.lengths[idx]
            new_max = max(cur_max, l)
            if cur and (new_max * (len(cur) + 1) > self.max_tokens or len(cur) >= self.max_batch_size):
                batches.append(cur)
                cur = [idx]
                cur_max = l
            else:
                cur.append(idx)
                cur_max = new_max
        if cur:
            batches.append(cur)

        if self.shuffle:
            rng.shuffle(batches)
        return batches

    def __iter__(self):
        self._batches = self._build_batches(self.epoch)
        self.epoch += 1
        for b in self._batches:
            yield b

    def __len__(self) -> int:
        return len(self._batches)


class LoRALinear(nn.Module):
    """Лёгкий адаптер низкого ранга (LoRA) поверх замороженного линейного слоя энкодера."""

    def __init__(self, base: nn.Linear, r: int = 32, alpha: float = 64.0, dropout: float = 0.05):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.scale = alpha / r
        self.drop = nn.Dropout(dropout)
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        dx = self.drop(x)
        lora_out = F.linear(F.linear(dx, self.lora_A.to(dx.dtype)), self.lora_B.to(dx.dtype)) * self.scale
        return base_out + lora_out.to(base_out.dtype)


def apply_lora(backbone: nn.Module, r: int, alpha: float, dropout: float = 0.05) -> int:
    """Замораживает базовый энкодер и оборачивает его линейные слои в LoRALinear."""
    for p in backbone.parameters():
        p.requires_grad = False

    replaced = 0
    for name, module in list(backbone.named_modules()):
        if "pooler" in name or "embeddings" in name or "head" in name:
            continue
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and min(child.in_features, child.out_features) >= 64:
                setattr(module, child_name, LoRALinear(child, r=r, alpha=alpha, dropout=dropout))
                replaced += 1
    return replaced


class BandedBiaffineSpanModel(nn.Module):
    """
    Энкодер с ленточной биаффинной головой:
    - оценивает логит NONE по [CLS];
    - оценивает все спаны токенов шириной 1..max_span_width внутри реплик покупателя;
    - параллельно предсказывает вспомогательный бинарный флаг наличия цены в окне.
    """

    def __init__(
        self,
        model_name: str,
        max_span_width: int = 16,
        span_dim: int = 256,
        dropout: float = 0.15,
        grad_checkpointing: bool = True,
        lora_r: int = 32,
        lora_alpha: float = 64.0,
        backbone_dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.max_span_width = max_span_width
        self.config = AutoConfig.from_pretrained(model_name)
        if hasattr(self.config, "use_cache"):
            self.config.use_cache = False

        self.backbone = AutoModel.from_pretrained(
            model_name,
            config=self.config,
            dtype=backbone_dtype if lora_r > 0 else torch.float32,
        )

        if lora_r > 0:
            n_rep = apply_lora(self.backbone, r=lora_r, alpha=lora_alpha, dropout=0.05)
            print(f"LoRA (r={lora_r}, alpha={lora_alpha}) подключена к {n_rep} линейным слоям")

        if grad_checkpointing and hasattr(self.backbone, "gradient_checkpointing_enable"):
            self.backbone.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            if lora_r > 0 and hasattr(self.backbone, "enable_input_require_grads"):
                self.backbone.enable_input_require_grads()

        h_dim = self.config.hidden_size
        # Обучаемый эмбеддинг стороны диалога (0 - заголовок, 1 - покупатель, 2 - продавец)
        self.side_emb = nn.Embedding(3, h_dim)
        nn.init.zeros_(self.side_emb.weight)

        # Проекции начала и конца спана + биаффинная матрица взаимодействия
        self.start_mlp = nn.Sequential(
            nn.Linear(h_dim, span_dim),
            nn.LayerNorm(span_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.end_mlp = nn.Sequential(
            nn.Linear(h_dim, span_dim),
            nn.LayerNorm(span_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.biaffine_U = nn.Parameter(torch.empty(span_dim, span_dim))
        nn.init.xavier_uniform_(self.biaffine_U)

        self.start_lin = nn.Linear(span_dim, 1)
        self.end_lin = nn.Linear(span_dim, 1)
        self.width_bias = nn.Parameter(torch.zeros(max_span_width))

        self.none_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(h_dim, 1),
        )
        self.aux_has_price = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(h_dim, 1),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_side: torch.Tensor,
        token_msg_id: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        h = out.last_hidden_state.float() + self.side_emb(token_side)

        cls_h = h[:, 0, :]
        none_logit = self.none_head(cls_h)
        has_price_logit = self.aux_has_price(cls_h).squeeze(-1)

        s = self.start_mlp(h)
        e = self.end_mlp(h)
        W = self.max_span_width

        # Собираем скользящую ленту концов спана шириной W вместо полной матрицы seq_len x seq_len
        e_pad = F.pad(e, (0, 0, 0, W - 1))
        e_win = e_pad.unfold(1, W, 1).transpose(2, 3)

        sw = torch.matmul(s, self.biaffine_U)
        bi_score = (sw.unsqueeze(2) * e_win).sum(dim=-1)

        lin_s = self.start_lin(s)
        lin_e_tok = self.end_lin(e).squeeze(-1)
        lin_e = F.pad(lin_e_tok, (0, W - 1)).unfold(1, W, 1)

        span_logits = bi_score + lin_s + lin_e + self.width_bias.view(1, 1, W)

        # Разрешаем только спаны, которые начинаются и заканчиваются внутри одной реплики покупателя
        msg_pad = F.pad(token_msg_id, (0, W - 1), value=-1)
        end_msg_id = msg_pad.unfold(1, W, 1)
        valid_mask = (token_msg_id.unsqueeze(2) >= 0) & (token_msg_id.unsqueeze(2) == end_msg_id)

        span_logits = span_logits.masked_fill(~valid_mask, -1e9)
        bsz, seq_len, _ = span_logits.shape
        all_logits = torch.cat([none_logit, span_logits.reshape(bsz, seq_len * W)], dim=1)

        return {
            "all_logits": all_logits,
            "none_logit": none_logit.squeeze(-1),
            "span_logits": span_logits,
            "valid_mask": valid_mask,
            "has_price_logit": has_price_logit,
        }


def compute_mml_loss_sum(
    all_logits: torch.Tensor,
    has_price_logit: torch.Tensor,
    gold_indices: list[list[int]],
    has_price: torch.Tensor,
    loss_weight: torch.Tensor,
    aux_weight: float = 0.2,
) -> tuple[torch.Tensor, float]:
    """
    Marginal Maximum Likelihood (MML): суммирует вероятности всех вхождений
    правильной цены через logsumexp, не штрафуя модель за выбор любого из повторов.
    Возвращает взвешенную сумму лосса по батчу и сумму весов для аккумуляции градиентов.
    """
    log_probs = F.log_softmax(all_logits, dim=-1)
    span_losses = []
    for b, g_idx in enumerate(gold_indices):
        idx_t = torch.tensor(g_idx, device=all_logits.device, dtype=torch.long)
        span_losses.append(-torch.logsumexp(log_probs[b, idx_t], dim=0))
    span_loss = torch.stack(span_losses)

    aux_loss = F.binary_cross_entropy_with_logits(has_price_logit, has_price, reduction="none")
    total_sum = ((span_loss + aux_weight * aux_loss) * loss_weight).sum()
    return total_sum, float(loss_weight.sum().item())


@torch.no_grad()
def predict_candidates(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype,
    top_k: int = 5,
) -> dict[str, dict]:
    """
    Прогоняет окна через модель, объединяет перекрывающиеся чанки по посимвольным
    координатам и возвращает калиброванные вероятности NONE и топ-K кандидатов.
    """
    model.eval()
    chat_occ: dict[str, dict[tuple[int, int], tuple[float, str]]] = defaultdict(dict)
    all_chat_ids = set()

    for batch in tqdm(loader, desc="Инференс", leave=False):
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        token_side = batch["token_side"].to(device, non_blocking=True)
        token_msg_id = batch["token_msg_id"].to(device, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            out = model(input_ids, attention_mask, token_side, token_msg_id)

        # Нормируем логиты спанов относительно логита NONE текущего окна
        rel_logits = (out["span_logits"] - out["none_logit"].view(-1, 1, 1)).cpu()
        valid_mask = out["valid_mask"].cpu()

        for b, meta in enumerate(batch["meta"]):
            cid = meta["chat_id"]
            all_chat_ids.add(cid)
            d_text = meta["dialog_text"]
            offsets = meta["clean_offsets"]
            rl = rel_logits[b]
            vm = valid_mask[b]

            cand_pos = torch.nonzero(vm & (rl > -8.0), as_tuple=False)
            occ_dict = chat_occ[cid]
            for i_t, w_t in cand_pos.tolist():
                j_t = i_t + w_t
                if j_t >= len(offsets):
                    continue
                cs = offsets[i_t][0]
                ce = offsets[j_t][1]
                if cs >= ce:
                    continue
                score = float(rl[i_t, w_t].item())
                key = (cs, ce)
                prev = occ_dict.get(key)
                # Если один и тот же физический спан попал в два окна - берём лучший скор
                if prev is None or score > prev[0]:
                    occ_dict[key] = (score, d_text[cs:ce])

    results = {}
    for cid in all_chat_ids:
        occ_dict = chat_occ.get(cid, {})
        if not occ_dict:
            results[cid] = {"p_none": 1.0, "cands": []}
            continue

        # Объединяем скоры разных вхождений одинаковой строки через logsumexp
        text_scores: dict[str, list[float]] = defaultdict(list)
        for score, txt in occ_dict.values():
            text_scores[txt].append(score)

        text_log_weights = {}
        for txt, scores in text_scores.items():
            m = max(scores)
            text_log_weights[txt] = m + math.log(sum(math.exp(s - m) for s in scores))

        # Softmax поверх базы 0.0 (NONE) и всех уникальных кандидатов чата
        all_logs = [0.0] + list(text_log_weights.values())
        m_all = max(all_logs)
        log_z = m_all + math.log(sum(math.exp(v - m_all) for v in all_logs))

        p_none = math.exp(0.0 - log_z)
        cands = sorted(
            [(txt, math.exp(lw - log_z)) for txt, lw in text_log_weights.items()],
            key=lambda x: x[1],
            reverse=True,
        )[:top_k]
        results[cid] = {"p_none": p_none, "cands": cands}

    return results


def decode_argmax(df: pd.DataFrame, cand_dict: dict[str, dict]) -> list[str]:
    """Выбирает лучший кандидат по максимальной вероятности (сравнивая с p_none)."""
    preds = []
    for row in df.itertuples(index=False):
        entry = cand_dict.get(str(row.chat_id), {"p_none": 1.0, "cands": []})
        cands = entry["cands"]
        preds.append(cands[0][0] if (cands and cands[0][1] >= entry["p_none"]) else "NONE")
    return preds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=".")
    parser.add_argument("--out_dir", type=str, default="runs/ruroberta_v2_f1")
    parser.add_argument("--model_name", type=str, default="ai-forever/ruRoberta-large")
    parser.add_argument("--fold", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max_tokens", type=int, default=2048)
    parser.add_argument("--eval_max_tokens", type=int, default=4096)
    parser.add_argument("--max_batch_size", type=int, default=24)
    parser.add_argument("--target_batch_size", type=int, default=16)
    parser.add_argument("--lora_r", type=int, default=32)
    parser.add_argument("--lora_alpha", type=float, default=64.0)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--head_lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--stride", type=int, default=128)
    parser.add_argument("--max_span_width", type=int, default=16)
    parser.add_argument("--use_8bit_adam", action="store_true")
    parser.add_argument("--no_grad_ckpt", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed + args.fold)
    os.makedirs(args.out_dir, exist_ok=True)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = device.type == "cuda" and amp_dtype == torch.float16
    print(f"Устройство: {device} | тип точности: {amp_dtype} | модель: {args.model_name} | фолд: {args.fold}")

    train_folds = pd.read_csv(data_dir / "train_folds.csv", dtype=str, keep_default_na=False)
    train_folds["fold"] = train_folds["fold"].astype(int)
    val_holdout = pd.read_csv(data_dir / "val.csv", dtype=str, keep_default_na=False)
    test_df = pd.read_csv(data_dir / "test.csv", dtype=str, keep_default_na=False)

    tr_df = train_folds[train_folds["fold"] != args.fold].reset_index(drop=True)
    va_df = train_folds[train_folds["fold"] == args.fold].reset_index(drop=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    collate_fn = SpanCollator(tokenizer.pad_token_id or 0)

    tr_ex = prepare_examples(tr_df, tokenizer, args.max_length, args.stride, args.max_span_width, is_test=False)
    va_ex = prepare_examples(va_df, tokenizer, args.max_length, args.stride, args.max_span_width, is_test=False)
    ho_ex = prepare_examples(val_holdout, tokenizer, args.max_length, args.stride, args.max_span_width, is_test=False)
    te_ex = prepare_examples(test_df, tokenizer, args.max_length, args.stride, args.max_span_width, is_test=True)

    tr_sampler = TokenBudgetBatchSampler(
        [len(x["input_ids"]) for x in tr_ex],
        max_tokens=args.max_tokens,
        max_batch_size=args.max_batch_size,
        shuffle=True,
        seed=args.seed + args.fold,
    )
    va_sampler = TokenBudgetBatchSampler([len(x["input_ids"]) for x in va_ex], max_tokens=args.eval_max_tokens, max_batch_size=32, shuffle=False)
    ho_sampler = TokenBudgetBatchSampler([len(x["input_ids"]) for x in ho_ex], max_tokens=args.eval_max_tokens, max_batch_size=32, shuffle=False)
    te_sampler = TokenBudgetBatchSampler([len(x["input_ids"]) for x in te_ex], max_tokens=args.eval_max_tokens, max_batch_size=32, shuffle=False)

    tr_loader = DataLoader(SpanDataset(tr_ex), batch_sampler=tr_sampler, collate_fn=collate_fn, num_workers=0, pin_memory=False)
    va_loader = DataLoader(SpanDataset(va_ex), batch_sampler=va_sampler, collate_fn=collate_fn, num_workers=0, pin_memory=False)
    ho_loader = DataLoader(SpanDataset(ho_ex), batch_sampler=ho_sampler, collate_fn=collate_fn, num_workers=0, pin_memory=False)
    te_loader = DataLoader(SpanDataset(te_ex), batch_sampler=te_sampler, collate_fn=collate_fn, num_workers=0, pin_memory=False)

    model = BandedBiaffineSpanModel(
        args.model_name,
        max_span_width=args.max_span_width,
        grad_checkpointing=not args.no_grad_ckpt,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        backbone_dtype=amp_dtype,
    ).to(device)

    trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}
    trainable_cnt = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_cnt = sum(p.numel() for p in model.parameters())
    print(f"Обучаемые параметры: {trainable_cnt / 1e6:.2f}M / {total_cnt / 1e6:.2f}M ({100 * trainable_cnt / total_cnt:.2f}%)")

    # Разделяем learning rate: более аккуратный для LoRA-слоёв энкодера и выше для новой спан-головы
    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias", "norm.weight")
    bb_dec, bb_no, hd_dec, hd_no = [], [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_bb = n.startswith("backbone.")
        is_nd = any(nd in n for nd in no_decay)
        if is_bb and not is_nd:
            bb_dec.append(p)
        elif is_bb:
            bb_no.append(p)
        elif not is_nd:
            hd_dec.append(p)
        else:
            hd_no.append(p)

    param_groups = [
        g
        for g in [
            {"params": bb_dec, "lr": args.lr, "weight_decay": args.weight_decay},
            {"params": bb_no, "lr": args.lr, "weight_decay": 0.0},
            {"params": hd_dec, "lr": args.head_lr, "weight_decay": args.weight_decay},
            {"params": hd_no, "lr": args.head_lr, "weight_decay": 0.0},
        ]
        if g["params"]
    ]

    if args.use_8bit_adam:
        import bitsandbytes as bnb
        optimizer = bnb.optim.AdamW8bit(param_groups)
    else:
        optimizer = torch.optim.AdamW(param_groups)

    est_opt_steps = max(1, math.ceil(len(tr_ex) / args.target_batch_size) * args.epochs)
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.08 * est_opt_steps), int(est_opt_steps * 1.05))
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    best_f1 = -1.0
    best_ckpt = out_dir / "best.pt"

    def evaluate_and_save(tag: str):
        nonlocal best_f1
        va_cands = predict_candidates(model, va_loader, device, amp_dtype)
        res = compute_metrics(va_df, decode_argmax(va_df, va_cands))
        print(f"\n[{tag}] Валидация OOF (фолд {args.fold}):")
        print_metrics(res)
        if res["macro_f1"] > best_f1:
            best_f1 = res["macro_f1"]
            # Сохраняем на диск только обучаемые веса (LoRA + спан-голова)
            state = {k: v.detach().cpu() for k, v in model.state_dict().items() if k in trainable_names}
            torch.save(state, best_ckpt)
            print(f"  -> Сохранён новый лучший чекпоинт (Macro-F1={best_f1:.5f})")
        model.train()

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss_sum = 0.0
        running_weight_sum = 0.0
        accum_examples = 0

        total_batches = len(tr_loader)
        mid_batch = total_batches // 2
        pbar = tqdm(enumerate(tr_loader, 1), total=total_batches, desc=f"Эпоха {epoch}/{args.epochs}")

        for step, batch in pbar:
            bsz = batch["input_ids"].size(0)
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            token_side = batch["token_side"].to(device, non_blocking=True)
            token_msg_id = batch["token_msg_id"].to(device, non_blocking=True)
            has_price = batch["has_price"].to(device, non_blocking=True)
            loss_weight = batch["loss_weight"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                out = model(input_ids, attention_mask, token_side, token_msg_id)
                loss_sum, w_sum = compute_mml_loss_sum(
                    out["all_logits"],
                    out["has_price_logit"],
                    batch["gold_indices"],
                    has_price,
                    loss_weight,
                )
                loss_scaled = loss_sum / args.target_batch_size

            scaler.scale(loss_scaled).backward()
            running_loss_sum += float(loss_sum.item())
            running_weight_sum += w_sum
            accum_examples += bsz

            # Шаг оптимизатора после накопления target_batch_size примеров
            if accum_examples >= args.target_batch_size or step == total_batches:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                accum_examples = 0

            if step % 40 == 0:
                pbar.set_postfix(loss=f"{running_loss_sum / max(running_weight_sum, 1e-6):.4f}", bsz=bsz)

            if epoch >= 2 and step == mid_batch:
                evaluate_and_save(f"Эпоха {epoch - 0.5:.1f}")

        evaluate_and_save(f"Эпоха {epoch:.1f}")

    # Загружаем лучший чекпоинт и сохраняем вероятности кандидатов для OOF, val и test
    loaded = torch.load(best_ckpt, map_location=device, weights_only=True)
    _, unexpected = model.load_state_dict(loaded, strict=False)
    assert len(unexpected) == 0, f"Неожиданные ключи в чекпоинте: {unexpected}"

    oof_cands = predict_candidates(model, va_loader, device, amp_dtype)
    ho_cands = predict_candidates(model, ho_loader, device, amp_dtype)
    te_cands = predict_candidates(model, te_loader, device, amp_dtype)

    print("\n=== Итоговый OOF по фолду (argmax) ===")
    print_metrics(compute_metrics(va_df, decode_argmax(va_df, oof_cands)))

    print("\n=== Итоговая проверка на отложенном val.csv (argmax) ===")
    print_metrics(compute_metrics(val_holdout, decode_argmax(val_holdout, ho_cands)))

    (out_dir / "oof_cands.json").write_text(json.dumps(oof_cands, ensure_ascii=False), encoding="utf-8")
    (out_dir / "val_cands.json").write_text(json.dumps(ho_cands, ensure_ascii=False), encoding="utf-8")
    (out_dir / "test_cands.json").write_text(json.dumps(te_cands, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()