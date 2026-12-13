# prep_rerank_data.py
import json
from pathlib import Path

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
VERTICALS = ["Goods", "Transport", "Realty", "Services"]
VERTICAL_RU = {
    "Goods": "Товары",
    "Transport": "Транспорт",
    "Realty": "Недвижимость",
    "Services": "Услуги",
}

# Директории с предсказаниями 5 фолдов ruRoberta-large и 5 фолдов RuModernBERT (этап 1)
ROB_RUNS = [
    "runs/ruroberta_v2_f0",
    "runs/ruroberta_v2_f1",
    "runs/ruroberta_v2_f2",
    "runs/ruroberta_v2_f3",
    "runs/ruroberta_v2_f4",
]
MOD_RUNS = [
    "runs/rumodernbert_f0",
    "runs/rumodernbert_f1",
    "runs/rumodernbert_f2",
    "runs/rumodernbert_f3",
    "runs/rumodernbert_f4",
]


def load_json(p: Path) -> dict:
    """Читает JSON-файл в кодировке UTF-8."""
    return json.loads(p.read_text(encoding="utf-8"))


def merge_oof(runs: list[str]) -> dict:
    """Склеивает Out-of-Fold (OOF) предсказания по 5 фолдам в единый словарь по chat_id."""
    out = {}
    for r in runs:
        out.update(load_json(Path(r) / "oof_cands.json"))
    return out


def blend_split(chat_ids: list[str], rob_list: list[dict], mod_list: list[dict], is_oof: bool) -> dict:
    """
    Объединяет вероятности семейств ruRoberta-large и RuModernBERT (50/50) по каждому chat_id.

    Для OOF (is_oof=True) используются предсказания ровно двух моделей (по одной на семейство
    из соответствующего фолда), для val/test (is_oof=False) — усреднение по всем 10 моделям.

    Возвращает словарь с полями:
      p_none, cands (топ-5: [[text, p_ens], ...]),
      p_none_rob, p_none_mod, std_none, n_none_top1, n_models, max_p,
      cand_stats: {text: [p_rob, p_mod, std_all, n_models_top1]}
    """
    out = {}
    for cid in chat_ids:
        if is_oof:
            r_entries = [rob_list[0][cid]]
            m_entries = [mod_list[0][cid]]
        else:
            r_entries = [d[cid] for d in rob_list]
            m_entries = [d[cid] for d in mod_list]
        all_entries = r_entries + m_entries

        # Усредняем вероятность отсутствия цены (NONE) внутри каждого семейства и между ними
        p_none_r = float(np.mean([e["p_none"] for e in r_entries]))
        p_none_m = float(np.mean([e["p_none"] for e in m_entries]))
        p_none = 0.5 * p_none_r + 0.5 * p_none_m
        std_none = float(np.std([e["p_none"] for e in all_entries]))

        # Собираем все уникальные текстовые спаны, предложенные хотя бы одной моделью
        texts = set()
        r_maps = [dict(e["cands"]) for e in r_entries]
        m_maps = [dict(e["cands"]) for e in m_entries]
        for mp in r_maps + m_maps:
            texts.update(mp.keys())

        scored = []
        cand_stats = {}
        for t in texts:
            pr = float(np.mean([mp.get(t, 0.0) for mp in r_maps]))
            pm = float(np.mean([mp.get(t, 0.0) for mp in m_maps]))
            p_ens = 0.5 * pr + 0.5 * pm
            all_p = [mp.get(t, 0.0) for mp in r_maps + m_maps]
            std_p = float(np.std(all_p))
            # Сколько отдельных моделей поставили этот спан на 1-е место выше NONE
            n_top1 = sum(
                1 for e in all_entries
                if e["cands"] and e["cands"][0][0] == t and e["cands"][0][1] >= e["p_none"]
            )
            scored.append((t, p_ens))
            cand_stats[t] = [round(pr, 6), round(pm, 6), round(std_p, 6), n_top1]

        # Сортируем кандидатов по убыванию вероятности ансамбля и оставляем топ-5
        scored.sort(key=lambda x: x[1], reverse=True)
        top5 = [[t, round(p, 6)] for t, p in scored[:5]]
        top_stats = {t: cand_stats[t] for t, _ in top5}

        # Максимальная уверенность ансамбля (между NONE и лучшим кандидатом) — критерий отбора сложных чатов
        max_p = max([p_none] + [p for _, p in top5[:1]])
        n_none_top1 = sum(
            1 for e in all_entries
            if (not e["cands"]) or e["p_none"] > e["cands"][0][1]
        )

        out[cid] = {
            "p_none": round(p_none, 6),
            "p_none_rob": round(p_none_r, 6),
            "p_none_mod": round(p_none_m, 6),
            "std_none": round(std_none, 6),
            "n_none_top1": n_none_top1,
            "n_models": len(all_entries),
            "max_p": round(max_p, 6),
            "cands": top5,
            "cand_stats": top_stats,
        }
    return out


def format_dialog(payload_str: str) -> str:
    """Форматирует JSON-переписку в читаемый текст с ролями Покупатель/Продавец."""
    msgs = json.loads(payload_str)
    lines = []
    for m in msgs:
        role = "Продавец" if bool(m.get("side", False)) else "Покупатель"
        text = str(m.get("text") or "").strip()
        lines.append(f"{role}: {text}")
    return "\n".join(lines)


def main():
    out_dir = Path("rerank_data")
    out_dir.mkdir(exist_ok=True)

    train_df = pd.read_csv("train_folds.csv", dtype=str, keep_default_na=False)
    val_df = pd.read_csv("val.csv", dtype=str, keep_default_na=False)
    test_df = pd.read_csv("test.csv", dtype=str, keep_default_na=False)

    # Загружаем OOF, val и test предсказания обоих семейств энкодеров
    oof_rob = merge_oof(ROB_RUNS)
    oof_mod = merge_oof(MOD_RUNS)
    val_rob = [load_json(Path(r) / "val_cands.json") for r in ROB_RUNS]
    val_mod = [load_json(Path(r) / "val_cands.json") for r in MOD_RUNS]
    test_rob = [load_json(Path(r) / "test_cands.json") for r in ROB_RUNS]
    test_mod = [load_json(Path(r) / "test_cands.json") for r in MOD_RUNS]

    oof_b = blend_split(train_df["chat_id"].tolist(), [oof_rob], [oof_mod], is_oof=True)
    val_b = blend_split(val_df["chat_id"].tolist(), val_rob, val_mod, is_oof=False)
    test_b = blend_split(test_df["chat_id"].tolist(), test_rob, test_mod, is_oof=False)

    (out_dir / "oof_blended.json").write_text(json.dumps(oof_b, ensure_ascii=False), encoding="utf-8")
    (out_dir / "val_blended.json").write_text(json.dumps(val_b, ensure_ascii=False), encoding="utf-8")
    (out_dir / "test_blended.json").write_text(json.dumps(test_b, ensure_ascii=False), encoding="utf-8")
    print("Агрегированные предсказания 10 энкодеров сохранены в rerank_data/")

    # 1. Диагностика: сколько сложных диалогов (max_p < thr) отбирается для реранкинга
    # и какую долю ошибок первого этапа на val.csv они покрывают
    print("\n=== Доля сложных диалогов для второго этапа (max_p < thr) ===")
    for thr in [0.995, 0.99, 0.985, 0.98]:
        c_oof = sum(1 for v in oof_b.values() if v["max_p"] < thr)
        c_val = sum(1 for v in val_b.values() if v["max_p"] < thr)
        c_tst = sum(1 for v in test_b.values() if v["max_p"] < thr)

        val_err = val_cov = 0
        for r in val_df.itertuples(index=False):
            e = val_b[r.chat_id]
            yp = e["cands"][0][0] if (e["cands"] and e["cands"][0][1] >= e["p_none"]) else "NONE"
            if yp != r.target:
                val_err += 1
                if e["max_p"] < thr:
                    val_cov += 1
        print(
            f"  порог={thr:.3f} | OOF: {c_oof:4d} ({100*c_oof/len(oof_b):4.1f}%) | "
            f"VAL: {c_val:4d} ({100*c_val/len(val_b):4.1f}%, покрывает {val_cov}/{val_err} ошибок val) | "
            f"TEST: {c_tst:4d} ({100*c_tst/len(test_b):4.1f}%)"
        )

    # 2. Проверка потолка полноты (Oracle Recall) среди топ-кандидатов на сложных OOF-диалогах
    print("\n=== Проверка фильтрации кандидатов на сложных OOF-диалогах (max_p < 0.995) ===")
    for min_p in [0.0, 1e-4, 5e-4, 1e-3, 5e-3]:
        kept_sum = 0
        n_hard = 0
        hits = total_pos = 0
        for r in train_df.itertuples(index=False):
            e = oof_b[r.chat_id]
            if e["max_p"] >= 0.995:
                continue
            n_hard += 1
            cands = [t for i, (t, p) in enumerate(e["cands"]) if p >= min_p or (i == 0 and p >= 1e-4)]
            kept_sum += len(cands)
            if r.target != "NONE":
                total_pos += 1
                if r.target in cands:
                    hits += 1
        print(
            f"  min_p={min_p:<6g} | ср. число кандидатов={kept_sum/n_hard:.2f} | "
            f"попадание эталона в пул={hits}/{total_pos} ({100*hits/total_pos:.2f}%)"
        )

    # 3. Распределение длины промптов для Qwen2.5-3B на сложных OOF-диалогах (max_p < 0.995)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    lens = []
    for r in train_df.itertuples(index=False):
        e = oof_b[r.chat_id]
        if e["max_p"] >= 0.995:
            continue
        dlg = format_dialog(r.payload)
        prompt = f"Категория: {VERTICAL_RU[r.vertical]}\nДиалог:\n{dlg}\n\nВарианты:\n0: NONE\n"
        for i, (t, _) in enumerate(e["cands"][:5], 1):
            prompt += f"{i}: {t}\n"
        lens.append(len(tok.encode(prompt, add_special_tokens=False)) + 60)

    arr = np.array(lens)
    print(f"\n=== Длина промпта Qwen2.5-3B в токенах (n={len(arr)}) ===")
    print(
        f"  mean={arr.mean():.1f} | p50={np.percentile(arr, 50):.0f} | p75={np.percentile(arr, 75):.0f} | "
        f"p90={np.percentile(arr, 90):.0f} | p95={np.percentile(arr, 95):.0f} | p99={np.percentile(arr, 99):.0f} | max={arr.max()}"
    )


if __name__ == "__main__":
    main()