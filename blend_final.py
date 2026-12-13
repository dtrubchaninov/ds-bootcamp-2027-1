# blend_final.py
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

# Четыре целевые вертикали Авито, по которым считается невзвешенный Macro-F1
VERTICALS = ["Goods", "Transport", "Realty", "Services"]


def compute_macro_f1(df: pd.DataFrame, pred_map: dict[str, str]) -> tuple[float, dict]:
    """
    Вычисляет официальную метрику соревнования — Macro-F1 по 4 вертикалям.
    Засчитывается только строгое посимвольное совпадение строки цены (pred == tgt)
    при условии, что в эталоне цена присутствует (tgt != "NONE").
    """
    details = {}
    f1s = []
    for v in VERTICALS:
        sub = df[df["vertical"] == v]
        c = p_cnt = t_cnt = 0
        for cid, tgt in zip(sub["chat_id"].values, sub["target"].values):
            pred = pred_map[cid]
            has_t = tgt != "NONE"
            has_p = pred != "NONE"
            if has_t:
                t_cnt += 1  # Сколько диалогов реально содержат цену покупателя (T)
            if has_p:
                p_cnt += 1  # Сколько диалогов модель посчитала содержащими цену (P)
            if has_t and has_p and pred == tgt:
                c += 1      # Сколько цен извлечено без единой опечатки (C)

        prec = c / p_cnt if p_cnt > 0 else 0.0
        rec = c / t_cnt if t_cnt > 0 else 0.0
        # Классическая формула F1 = 2 * C / (P + T); если положительных примеров нет — 1.0
        f1 = (2.0 * c / (p_cnt + t_cnt)) if (p_cnt + t_cnt) > 0 else 1.0
        details[v] = {"f1": f1, "prec": prec, "rec": rec, "C": c, "T": t_cnt, "P": p_cnt}
        f1s.append(f1)

    return float(sum(f1s) / len(f1s)), details


def average_qwen_folds(fold_dicts: list[dict]) -> dict:
    """
    Усредняет вероятности класса NONE и всех кандидатов цены по 5 фолдам
    реранкера Qwen2.5-3B (используется для отложенной выборки val.csv и теста test.csv).
    """
    all_cids = set()
    for d in fold_dicts:
        all_cids.update(d.keys())

    merged = {}
    for cid in all_cids:
        present = [d[cid] for d in fold_dicts if cid in d]
        n = len(present)
        p_none = sum(item["p_none"] for item in present) / n

        # Суммируем вероятности одинаковых текстовых спанов по всем фолдам
        cand_sums = {}
        for item in present:
            for text, prob in item["cands"]:
                cand_sums[text] = cand_sums.get(text, 0.0) + prob

        cands = sorted(
            [[t, s / n] for t, s in cand_sums.items()],
            key=lambda x: x[1],
            reverse=True,
        )
        merged[cid] = {"p_none": p_none, "cands": cands}
    return merged


def merge_oof_folds(fold_dicts: list[dict]) -> dict:
    """
    Склеивает Out-of-Fold (OOF) предсказания Qwen2.5-3B со всех 5 фолдов в единый словарь.
    Утечка исключена: каждый диалог оценивается только моделью того фолда, на котором он был в валидации.
    """
    merged = {}
    for d in fold_dicts:
        merged.update(d)
    return merged


def predict_blend(
    df: pd.DataFrame,
    enc_dict: dict,
    qwen_dict: dict,
    alpha: float,
    mode: str = "linear",
) -> dict[str, str]:
    """
    Объединяет распределения вероятностей 10 спан-энкодеров (этап 1) и 5-фолдового
    реранкера Qwen2.5-3B (этап 2), выбирая итоговый ответ (спан или NONE) по максимуму скора.

    Параметры:
    - alpha: вес доверия второму этапу (0.0 — только энкодеры, 1.0 — только Qwen).
    - mode:
        * "linear": (1 - alpha) * P_enc + alpha * P_Qwen (взвешенное арифметическое среднее).
        * "geom": (P_enc + eps)^(1 - alpha) * (P_Qwen + eps)^alpha (геометрическое среднее;
          требует согласованной уверенности обоих этапов и жёстче отсекает спорные ложные срабатывания).
    """
    # Малая добавка сглаживания, чтобы нулевая вероятность в одном из этапов не обнуляла произведение наглухо
    eps = 1e-6
    pred_map = {}

    for cid in df["chat_id"].values:
        e = enc_dict[cid]

        # Простые диалоги, не попавшие в пул реранкинга (или при alpha == 0.0), решаются напрямую энкодерами
        if cid not in qwen_dict or alpha == 0.0:
            cands = e["cands"]
            pred_map[cid] = cands[0][0] if (cands and cands[0][1] >= e["p_none"]) else "NONE"
            continue

        q = qwen_dict[cid]
        e_map = dict(e["cands"])
        q_map = dict(q["cands"])

        # Вычисляем итоговую вероятность отсутствия цены (NONE)
        if mode == "linear":
            p_none = (1.0 - alpha) * e["p_none"] + alpha * q["p_none"]
        else:
            p_none = ((e["p_none"] + eps) ** (1.0 - alpha)) * ((q["p_none"] + eps) ** alpha)

        # Базовой гипотезой ставим NONE и сравниваем с ней все уникальные кандидаты обоих этапов
        best_t, best_p = "NONE", p_none
        for t in set(e_map.keys()) | set(q_map.keys()):
            pe = e_map.get(t, 0.0)
            pq = q_map.get(t, 0.0)
            if mode == "linear":
                p = (1.0 - alpha) * pe + alpha * pq
            else:
                p = ((pe + eps) ** (1.0 - alpha)) * ((pq + eps) ** alpha)
            if p > best_p:
                best_p, best_t = p, t

        pred_map[cid] = best_t
    return pred_map


def print_details(title: str, macro_f1: float, details: dict):
    """Выводит сводку Macro-F1 и подробную разбивку Precision / Recall / F1 по каждой вертикали."""
    print(f"\n[{title}] Macro-F1: {macro_f1:.5f}")
    for v, info in details.items():
        if isinstance(info, dict):
            f1 = info.get("f1", 0.0)
            pr = info.get("precision", info.get("prec", 0.0))
            rc = info.get("recall", info.get("rec", 0.0))
            c = info.get("C", info.get("correct", ""))
            t = info.get("T", info.get("true", ""))
            p = info.get("P", info.get("pred", ""))
            print(f"  {v:<10} | F1={f1:.5f} | Prec={pr:.4f} | Rec={rc:.4f} | C={c}/{t} (P={p})")
        else:
            print(f"  {v:<10} | {info}")


def main():
    ap = argparse.ArgumentParser(description="Финальный блендинг 10 спан-энкодеров и 5 фолдов Qwen2.5-3B")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4], help="Список фолдов реранкера")
    ap.add_argument("--alpha", type=float, default=0.50, help="Вес реранкера Qwen2.5-3B в бленде (0..1)")
    ap.add_argument(
        "--mode",
        type=str,
        choices=["linear", "geom"],
        default="geom",
        help="Формула смешивания вероятностей: linear (линейная) или geom (геометрическая)",
    )
    ap.add_argument("--out", type=str, default="answer.csv", help="Путь для сохранения итогового сабмита")
    args = ap.parse_args()

    # Загружаем разбиения данных (chat_id строго как строки, чтобы не потерять ведущие нули и длинные ID)
    train_df = pd.read_csv("train_folds.csv", dtype=str, keep_default_na=False)
    val_df = pd.read_csv("val.csv", dtype=str, keep_default_na=False)
    test_df = pd.read_csv("test.csv", dtype=str, keep_default_na=False)

    # Загружаем агрегированные вероятности ансамбля 10 энкодеров этапа 1
    oof_enc = json.loads(Path("rerank_data/oof_blended.json").read_text(encoding="utf-8"))
    val_enc = json.loads(Path("rerank_data/val_blended.json").read_text(encoding="utf-8"))
    test_enc = json.loads(Path("rerank_data/test_blended.json").read_text(encoding="utf-8"))

    # Загружаем вероятности 5 фолдов Qwen2.5-3B этапа 2
    oof_folds, val_folds, test_folds = [], [], []
    for f in args.folds:
        base = Path(f"runs/qwen3b_rerank_f{f}")
        oof_folds.append(json.loads((base / "oof_qwen.json").read_text(encoding="utf-8")))
        val_folds.append(json.loads((base / "val_qwen.json").read_text(encoding="utf-8")))
        test_folds.append(json.loads((base / "test_qwen.json").read_text(encoding="utf-8")))

    oof_qwen = merge_oof_folds(oof_folds)
    val_qwen = average_qwen_folds(val_folds)
    test_qwen = average_qwen_folds(test_folds)

    print(f"Загружено фолдов Qwen2.5-3B: {len(args.folds)} ({args.folds})")
    print(f"Сложных диалогов обработано реранкером -> OOF: {len(oof_qwen)} | val.csv: {len(val_qwen)} | test.csv: {len(test_qwen)}")

    # Прогоняем сетку коэффициентов alpha для сравнения линейного и геометрического блендинга
    alphas = [0.0, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70, 1.0]

    for mode in ["linear", "geom"]:
        mode_label = "ЛИНЕЙНЫЙ (LINEAR)" if mode == "linear" else "ГЕОМЕТРИЧЕСКИЙ (GEOM)"
        print(f"\n================ РЕЖИМ БЛЕНДИНГА: {mode_label} ================")
        oof_scores = {}
        val_scores = {}
        val_details = {}
        for a in alphas:
            oof_m, _ = compute_macro_f1(train_df, predict_blend(train_df, oof_enc, oof_qwen, a, mode=mode))
            val_m, val_d = compute_macro_f1(val_df, predict_blend(val_df, val_enc, val_qwen, a, mode=mode))
            oof_scores[a] = oof_m
            val_scores[a] = val_m
            val_details[a] = val_d

        base_oof = oof_scores[0.0]
        base_val = val_scores[0.0]
        print(f"{'alpha':>6} | {'Полный 5-Fold OOF':>17} ({'прирост':>8}) | {'Отложенный val.csv':>18} ({'прирост':>8})")
        print("-" * 71)
        for a in alphas:
            print(
                f"{a:6.2f} | {oof_scores[a]:17.5f} ({oof_scores[a]-base_oof:+8.5f}) | "
                f"{val_scores[a]:18.5f} ({val_scores[a]-base_val:+8.5f})"
            )

        if mode == args.mode:
            chosen_val_scores = val_scores
            chosen_val_details = val_details
            chosen_base_val = base_val

    # Выбираем финальный alpha: заданный вручную или по сглаженному плато на val.csv (шаг 0.05 в [0.20..0.50])
    if args.alpha is not None:
        best_alpha = args.alpha
    else:
        grid = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
        smoothed = {}
        for i, a in enumerate(grid):
            neighbors = [chosen_val_scores[grid[j]] for j in range(max(0, i - 1), min(len(grid), i + 2))]
            smoothed[a] = float(np.mean(neighbors))
        best_alpha = max(smoothed, key=smoothed.get)
        print(
            f"\nАвтоматически выбран alpha по плато ({args.mode}): {best_alpha:.2f} "
            f"(средний F1 по 3 точкам на val.csv = {smoothed[best_alpha]:.5f})"
        )

    # Печатаем сравнение бейзлайна (10 энкодеров) и финального ансамбля по вертикалям на val.csv
    print_details("Бейзлайн: 10 спан-энкодеров (val.csv)", chosen_base_val, chosen_val_details[0.0])
    print_details(
        f"Финал: 10 энкодеров + 5 Qwen ({args.mode}, alpha={best_alpha:.2f}) на val.csv",
        chosen_val_scores[best_alpha],
        chosen_val_details[best_alpha],
    )

    # Формируем финальные предсказания для test.csv и считаем, сколько ответов скорректировал реранкер
    enc_only_test = predict_blend(test_df, test_enc, {}, 0.0, mode=args.mode)
    final_test = predict_blend(test_df, test_enc, test_qwen, best_alpha, mode=args.mode)

    changed = sum(1 for cid in test_df["chat_id"].values if enc_only_test[cid] != final_test[cid])
    print(
        f"\nИзменено предсказаний на test.csv реранкером Qwen относительно 10 энкодеров: "
        f"{changed}/{len(test_df)} ({100*changed/len(test_df):.2f}%)"
    )

    # Сохраняем итоговый сабмит в формате Stepik (chat_id,target_price)
    sub = pd.DataFrame({
        "chat_id": test_df["chat_id"].astype(str),
        "target_price": [final_test[cid] for cid in test_df["chat_id"].values],
    })
    sub.to_csv(args.out, index=False, encoding="utf-8")
    print(f"Файл сабмита сохранён: {args.out}")


if __name__ == "__main__":
    main()