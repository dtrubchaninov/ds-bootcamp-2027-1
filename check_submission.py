import json
import sys
import pandas as pd


def check_submission(sub_path: str = "answer.csv", test_path: str = "test.csv"):
    test = pd.read_csv(test_path, dtype=str, keep_default_na=False)
    sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)

    errors = []
    if list(sub.columns) != ["chat_id", "target_price"]:
        errors.append(f"Неверные колонки: {list(sub.columns)}")
    if len(sub) != len(test):
        errors.append(f"Число строк: {len(sub)} != {len(test)}")
    if sub["chat_id"].nunique() != len(sub) or set(sub["chat_id"]) != set(test["chat_id"]):
        errors.append("Несовпадение или дубликаты chat_id")
    if (sub["target_price"].str.strip() == "").sum() > 0:
        errors.append("Есть пустые значения target_price")
    if sub["target_price"].apply(lambda x: x.upper() == "NONE" and x != "NONE").sum() > 0:
        errors.append("Найдено NONE не в верхнем регистре")

    non_none = sub[sub["target_price"] != "NONE"]
    edge_ws = non_none["target_price"].apply(lambda x: x != x.strip()).sum()
    trail_q = non_none["target_price"].str.endswith("?").sum()

    merged = test.merge(sub, on="chat_id", how="inner")
    not_in_buyer = sum(
        1 for p_str, pred in zip(merged["payload"], merged["target_price"])
        if pred != "NONE"
        and not any(pred in str(m.get("text") or "") for m in json.loads(p_str) if not bool(m.get("side", False)))
    )

    print(f"File: {sub_path} | Rows: {len(sub)} | Non-NONE: {len(non_none)} ({100*len(non_none)/len(sub):.2f}%)")
    print(f"Edge whitespace: {edge_ws} | Trailing '?': {trail_q} | Not literal in buyer: {not_in_buyer}")
    if errors:
        print("[FAIL]", "; ".join(errors))
        sys.exit(1)
    print("[OK] Submission format is valid.")


if __name__ == "__main__":
    check_submission(sys.argv[1] if len(sys.argv) > 1 else "answer.csv")
