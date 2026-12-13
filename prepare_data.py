import argparse
import json
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold
from transformers import AutoTokenizer

# Константы и подготовка ролей
VERTICAL_RU = {
    "Goods": "Товары",
    "Transport": "Транспорт",
    "Realty": "Недвижимость",
    "Services": "Услуги",
}


def build_dialog(payload_str: str) -> tuple[str, list[tuple[int, int, int]], list[tuple[int, int, int]]]:
    """
    Возвращает в конце:
      dialog_text: склеенный диалог с префиксами ролей
      msg_spans: [(start, end, side_id)] для всей реплики (1=покупатель, 2=продавец)
      buyer_body_spans: [(body_start, body_end, msg_idx)] строго тело реплики покупателя
    """
    msgs = json.loads(payload_str)
    parts = []
    msg_spans = []
    buyer_body_spans = []
    cursor = 0 # посимвольный указатель конца будущей строки dialog_text

    for idx, m in enumerate(msgs):
        is_seller = bool(m.get("side", False))
        text = str(m.get("text") or "")
        prefix = "Продавец: " if is_seller else "Покупатель: "
        
        if idx > 0:
            parts.append("\n")
            cursor += 1

        # фиксируем три ключевые точки полуинтервала [start, end)
        # символ первого символа прификс роли
        full_start = cursor
        parts.append(prefix)
        cursor += len(prefix)

        # индекс сразу за последним символом text
        body_start = cursor
        parts.append(text)
        cursor += len(text)
        body_end = cursor

        # попадает любая реплика от full_start до body_end с кодом роли
        msg_spans.append((full_start, body_end, 2 if is_seller else 1))

        # поподают только реплики покупателя
        if not is_seller and body_end > body_start:
            buyer_body_spans.append((body_start, body_end, idx))

    return "".join(parts), msg_spans, buyer_body_spans


def find_clean_char_matches(target: str, dialog_text: str,
    buyer_body_spans: list[tuple[int, int, int]]) -> list[tuple[int, int, int]]:
    """Ищет все точные вхождения target внутри реплик покупателя"""

    # представляем target в виде регулярного
    pat = re.escape(target)
    if target and target[0].isdigit():
        pat = r"(?<!\d)" + pat
    if target and target[-1].isdigit():
        pat = pat + r"(?!\d)"
    regex = re.compile(pat)

    # поиск по репликам покупателя и возращение отрезка цены
    matches = []
    for b_start, b_end, msg_idx in buyer_body_spans:
        sub = dialog_text[b_start:b_end]
        for m in regex.finditer(sub):
            matches.append((b_start + m.start(), b_start + m.end(), msg_idx))
    return matches

def get_clean_offset(text: str, start: int, end: int) -> tuple[int, int]:
    """отрезает все пробельные символы по краям символьного отрезка"""

    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end

def check_tokenizer_alignment(df: pd.DataFrame, model_name: str, max_length: int = 512, stride: int = 128, max_span_width: int = 16):
    """главная задача этой функции выдать отчёт в консоль, что выбранный токенизатор
    в данном случае ruRoberta или RuModernBERT не режет наши целевые цены поперёк токенов."""    
    print(f"\nChecking alignment for: {model_name}")
    tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)

    non_none = df[df["target"] != "NONE"]
    total = len(non_none)
    found_char = 0
    found_tok = 0
    missed_examples = []

    for _, row in non_none.iterrows():

        # подготовка данных
        tgt = row["target"]
        header = f"Категория: {VERTICAL_RU[row['vertical']]}"
        dialog_text, _, buyer_body_spans = build_dialog(row["payload"])
        char_matches = find_clean_char_matches(tgt, dialog_text, buyer_body_spans)

        # отсечение редких невалидных строк
        if not char_matches:
            continue
        found_char += 1

        # превращаем сырой текст в набор тензоров, готовых 
        # для подачи в трансформер
        enc = tok(
            header,
            dialog_text,
            max_length=max_length,
            stride=stride,
            truncation="only_second",
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
        )

        aligned = False
        for c_idx in range(len(enc["input_ids"])):
            seq_ids = enc.sequence_ids(c_idx)
            offsets = enc["offset_mapping"][c_idx]
            start_map = {}
            end_map = {}
            for t_idx, (sid, (s, e)) in enumerate(zip(seq_ids, offsets)):
                if sid != 1 or s >= e:
                    continue
                cs, ce = get_clean_offset(dialog_text, s, e)
                if cs < ce:
                    start_map.setdefault(cs, t_idx)
                    end_map[ce] = t_idx

            for cs, ce, _ in char_matches:
                if cs in start_map and ce in end_map:
                    ti, tj = start_map[cs], end_map[ce]
                    if 0 <= tj - ti < max_span_width:
                        aligned = True
                        break
            if aligned:
                break

        if aligned:
            found_tok += 1
        elif len(missed_examples) < 10:
            missed_examples.append((row["chat_id"], repr(tgt), dialog_text[max(0, char_matches[0][0] - 10): char_matches[0][1] + 10]))

    print(f" Процент эталонных цен в репликах покупателя на уровне обычных символов: {found_char}/{total} ({100*found_char/total:.2f}%)")
    print(f" Какой процент цен совпал с границами BPE токенов  : {found_tok}/{total} ({100*found_tok/total:.2f}%)")
    if missed_examples:
        print("Пример ошибки в определении границы токена: ")
        for ex in missed_examples:
            print("   ", ex)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=".")
    parser.add_argument("--model_name", type=str, default="ai-forever/ruRoberta-large")
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    train = pd.read_csv(data_dir / "train.csv", dtype=str, keep_default_na=False)
    print(f"Кол-во тренировачных строк: {len(train)}")

    # 1. Удаляем конфликтующие дубли payload (где один чат имеет и NONE, и цену)
    conflict_payloads = set(
        train.groupby("payload")["target"].nunique().loc[lambda s: s > 1].index
    )
    train = train[~train["payload"].isin(conflict_payloads)].copy()

    # 2. Дедуплицируем оставшиеся точные дубли
    train = train.drop_duplicates(subset=["payload"], keep="first").reset_index(drop=True)
    print(f"Очещенные уникальные строки в обучающией выборке: {len(train)} (удалено {len(conflict_payloads)} конфликтующих полезных нагрузок))")

    # 3. 5-fold StratifiedKFold по vertical + наличию цены
    strat_key = train["vertical"] + "_" + (train["target"] != "NONE").astype(str)
    skf = StratifiedKFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed)
    train["fold"] = -1
    
    for fold, (_, val_idx) in enumerate(skf.split(train, strat_key)):
        train.loc[val_idx, "fold"] = fold

    out_path = data_dir / "train_folds.csv"
    train.to_csv(out_path, index=False)
    print(f"Сохранение folds в {out_path}")

    # 4. Проверяем выравнивание выбранного токенизатора
    check_tokenizer_alignment(train, args.model_name)

if __name__ == "__main__":
    main()