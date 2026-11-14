"""Write report Table 6 with the answers of the current classifier.

    python make_table6.py      -> outputs/table6.md and outputs/table6.csv

Run it again once Bibidh's model replaces the baseline: the table then shows
the final system, which is what the report must describe.
"""

import pandas as pd

from pipeline import classify_detailed
from src import config
from src.table6_cases import CASES


def shorten(text, n=60):
    if text is None:
        return "None"
    text = str(text)
    if text == "":
        return '"" (empty)'
    if not text.strip():
        return '"     " (spaces)'
    return text if len(text) <= n else f"{text[:n - 15]}... ({len(text):,} chars)"


def main():
    rows = []
    for case, text, expected in CASES:
        try:
            out = classify_detailed(text)
            actual, model, error = out["label"], out["model"], ""
        except Exception as e:  # recorded, never hidden: this is evidence for the rubric
            actual, model, error = "ERROR", "", f"{type(e).__name__}: {e}"
        ok = "Yes" if error == "" and (expected == "any" or actual == expected) else "No"
        rows.append({"Input type": case, "Input": shorten(text),
                     "Expected output": "No error" if expected == "any" else expected,
                     "Actual output": actual, "Correct": ok, "Decided by": model, "Error": error})

    df = pd.DataFrame(rows)
    out = config.ROOT / "outputs"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "table6.csv", index=False, encoding="utf-8-sig")
    cols = ["Input type", "Input", "Expected output", "Actual output", "Correct"]
    md = ["Table 6. Behaviour of the final system on different inputs", "",
          df[cols].to_markdown(index=False), "",
          f"Errors: {(df.Error != '').sum()} of {len(df)} inputs. "
          f"Correct: {(df.Correct == 'Yes').sum()} of {len(df)}. "
          f"Classifier: {', '.join(sorted(set(df['Decided by']) - {''}))}."]
    (out / "table6.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
