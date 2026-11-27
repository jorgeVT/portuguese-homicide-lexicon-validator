# Verifying LLM Extractions without an LLM Judge — data and code

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24605348.svg)](https://doi.org/10.5281/zenodo.24605348)

This repository accompanies the paper *Verifying LLM Extractions without an LLM
Judge: A Portuguese Lexicon and Three Lines of Evidence on Brazilian Homicide
Investigations* (Valverde Tohalino, de Andrade Lopes, and Amancio). It contains the
Portuguese keyword lexicon, the validator that applies it, the extraction prompt,
and the data derived from the study: the values extracted by four LLMs, the
validator outcome for each cell, and the human annotations.

**The texts of the investigations are not included.** They are not anonymized and
contain the real names of the people involved. All documents are identified here by
random identifiers (`D0001`–`D1000`) that cannot be linked to the original case
numbers.

## Contents

```
lexicon/lexicon_evidence_score.json   the keyword lexicon (version 1.5)
validator/evidence_score_v2.py        the validator (Sec. 5 of the paper)
validator/run_validator.py            command-line wrapper to run it on your own data
prompt/system_prompt.txt              system prompt sent to the four models (verbatim)
prompt/user_message_template.txt      user message; {document_text} is the full document
data/extractions_<model>.csv          values extracted by each model, 18 variables
data/validator_outcomes.csv           validator outcome per document x model x variable
data/human_annotation.csv             240 human-annotated document-variable pairs
```

## Data

### `data/extractions_<model>.csv`

One row per document and one column per extracted variable (18 in total), as
returned by the model. Files: `gpt-5-nano`, `gemini-flash-2.5`, `claude-haiku-4.5`,
`claude-sonnet-4.6`. The GPT-5 Nano file has 998 rows: two documents have no
extraction from that model. An **empty cell is a JSON `null`** returned by the model;
`desconhecido` ("unknown") is a category the prompt offers for some variables.
Values outside the prompt's closed sets are kept as returned (see Sec. 7.1 of the
paper).

### `data/validator_outcomes.csv`

One row per cell (document x model x variable) for the 8 variables covered by the
lexicon.

| Column | Meaning |
|---|---|
| `doc_id`, `model`, `variable` | the cell |
| `extracted` | value extracted by the model (empty = null) |
| `outcome` | `CONFIRMED`, `CONTRADICTION`, `OMISSION`, `CONSISTENT_NULL`, `INDETERMINATE_NO_SIGNAL`, `INDETERMINATE_MULTI_VALUE` |
| `n_support`, `n_contra` | number of lexicon matches supporting / contradicting the value |
| `support_term`, `support_confidence` | strongest supporting term and its tier (`high`, `medium`, `low`) |
| `contra_term` | strongest contradicting term |

The sentences in which the terms were found are not included, because they may
contain personal names.

### `data/human_annotation.csv`

240 document-variable pairs, 30 for each lexicon variable, annotated by reading
the document without seeing the models' outputs.

| Column | Meaning |
|---|---|
| `doc_id`, `variable` | the pair |
| `annotation_round` | 1 or 2 (two rounds with different selection criteria; see Sec. 6.3) |
| `annotator_1` | value assigned by the main annotator (empty = no value stated in the text) |
| `double_annotated` | `True` for the 48 pairs annotated blind by a second annotator |
| `annotator_2` | second annotator's value; `not_applicable` where they judged the field not to apply |

Accuracy in the paper treats `null` and `desconhecido` as equivalent, and also
treats them as equal to `nao` for `causa_mortis_indicada` and `uso_substancias`
(Sec. 6.3). With that rule, these files reproduce the accuracies reported in the
paper (73.8%, 83.8%, 85.0%, and 87.5%) and Cohen's kappa of 0.83 (n = 46).

## Running the validator

The validator needs the document texts, so it cannot regenerate
`validator_outcomes.csv` from this repository. To run it on your own documents:

```bash
pip install pandas numpy
cd validator
python run_validator.py --texts my_texts.csv \
    --extractions ../data/extractions_gemini-flash-2.5.csv \
    --models "Gemini Flash 2.5" --out outcomes.csv
```

`my_texts.csv` needs the columns `doc_id` and `text`. Each extraction file needs
`doc_id` plus the 8 lexicon variables.

## License

The code (`validator/`) is released under the MIT License (`LICENSE`). The lexicon,
the prompt, and the data (`lexicon/`, `prompt/`, `data/`) are released under the
Creative Commons Attribution 4.0 International License (`LICENSE-DATA.md`).

## Citation

If you use these materials, please cite the paper (reference to be added upon
publication) and this archive: https://doi.org/10.5281/zenodo.24605348
