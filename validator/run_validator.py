"""Run the lexicon-based validator on your own documents and extractions.

The investigation texts used in the paper cannot be shared, so this script
cannot reproduce data/validator_outcomes.csv on its own. It shows how to run
the validator on any collection that has the same 8 lexicon variables.

Inputs (CSV, UTF-8):
  --texts        one row per document, columns: doc_id, text
  --extractions  one or more CSVs, one row per document, columns: doc_id plus
                 the 8 lexicon variables (the files in data/ have this format)
  --models       one label per extraction file, in the same order

Output:
  --out          one row per (document x model x variable) cell, with the
                 validator outcome and the lexicon terms behind it

Example:
  python run_validator.py --texts my_texts.csv \
      --extractions ../data/extractions_gemini-flash-2.5.csv \
      --models "Gemini Flash 2.5" --out outcomes.csv
"""
import argparse
from pathlib import Path

import pandas as pd

import evidence_score_v2 as ev

HERE = Path(__file__).resolve().parent
LEXICON = HERE.parent / "lexicon" / "lexicon_evidence_score.json"

# The validator was written with internal keys for the four models in the paper.
# Labels outside this table are passed through as given.
KNOWN = {"GPT-5 Nano": "df_gpt", "Gemini Flash 2.5": "df_gemini",
         "Claude Haiku 4.5": "df_claude1", "Claude Sonnet 4.6": "df_claude2"}

# Internal outcome names -> names used in the paper and in data/validator_outcomes.csv.
OUTCOME_NAMES = {"confirmed": "CONFIRMED", "contradiction": "CONTRADICTION",
                 "omission": "OMISSION", "null_ok": "CONSISTENT_NULL",
                 "indet_no_signal": "INDETERMINATE_NO_SIGNAL",
                 "indet_multi_value": "INDETERMINATE_MULTI_VALUE",
                 "indet_text_vague": "INDETERMINATE_TEXT_VAGUE",
                 "indet_null_silent": "INDETERMINATE_NULL_SILENT"}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--texts", required=True)
    ap.add_argument("--extractions", nargs="+", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if len(a.extractions) != len(a.models):
        ap.error("--extractions and --models must have the same length")

    texts = pd.read_csv(a.texts, dtype={"doc_id": str})
    # The validator indexes documents by an integer id, so string ids such as
    # "D0001" are mapped to integers here and mapped back in the output.
    to_int = {d: i for i, d in enumerate(texts.doc_id, start=1)}
    to_str = {i: d for d, i in to_int.items()}
    text_df = pd.DataFrame({"NumMP": texts.doc_id.map(to_int), "Text": texts.text, "TextP": texts.text})

    dfs = {}
    for path, label in zip(a.extractions, a.models):
        df = pd.read_csv(path, dtype={"doc_id": str})
        df = df[df.doc_id.isin(to_int)].copy()
        df["NumMP"] = df.pop("doc_id").map(to_int)
        dfs[KNOWN.get(label, label)] = df

    report = ev.run_evidence_score(text_df=text_df, dfs_llms=dfs, lexicon_path=LEXICON)
    out = report.df.copy()
    out["num_mp"] = out["num_mp"].map(to_str)
    out = out.rename(columns={"num_mp": "doc_id"})
    out["outcome"] = out["outcome"].map(lambda o: OUTCOME_NAMES.get(o, o))
    out.to_csv(a.out, index=False)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
