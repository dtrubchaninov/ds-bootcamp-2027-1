# metrics.py
import pandas as pd

VERTICALS = ("Goods", "Transport", "Realty", "Services")

def compute_metrics(df: pd.DataFrame, preds: list[str] | pd.Series) -> dict:
    """Точный расчёт метрик с stepik. Macro-F1 по всеи 4 вертикалям"""
    y_true = df["target"].astype(str).tolist()
    y_pred = [str(p) for p in preds]
    verts = df["vertical"].astype(str).tolist()

    per_v = {}
    for v in VERTICALS:
        C = P = T = 0
        for yt, yp, vv in zip(y_true, y_pred, verts):
            if vv != v:
                continue
            has_t = yt != "NONE"
            has_p = yp != "NONE"
            if has_t:
                T += 1
            if has_p:
                P += 1
            if has_t and has_p and yt == yp:
                C += 1
        f1 = (2.0 * C / (P + T)) if (P + T) > 0 else 0.0
        prec = C / P if P > 0 else 0.0
        rec = C / T if T > 0 else 0.0
        per_v[v] = {"F1": f1, "P_exact": prec, "R_exact": rec, "C": C, "P": P, "T": T}

    macro_f1 = sum(per_v[v]["F1"] for v in VERTICALS) / len(VERTICALS)
    return {"macro_f1": macro_f1, "per_vertical": per_v}


def print_metrics(res: dict) -> None:
    print(f"Macro-F1: {res['macro_f1']:.5f}")
    for v in VERTICALS:
        m = res["per_vertical"][v]
        print(
            f"  {v:<10} | F1={m['F1']:.5f} | Prec={m['P_exact']:.4f} | "
            f"Rec={m['R_exact']:.4f} | C={m['C']}/{m['T']} (P={m['P']})"
        )