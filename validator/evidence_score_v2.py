"""
================================================================================
EVIDENCE SCORE SYSTEM v2.0 — Textual Support Validation (TSV)
================================================================================
Lexicon-based validation of LLM extractions through textual support.

For every cell (document x model x variable), the validator searches the
document for lexicon terms that support or contradict the extracted value and
assigns one outcome: CONFIRMED, CONTRADICTION, OMISSION, NULL_OK (called
CONSISTENT_NULL in the paper), or one of the INDETERMINATE subtypes.

Main features:
  1. Word-boundary regex matching (e.g. "bar" does not match "barro")
  2. INDETERMINATE split into 4 explanatory subtypes
  3. Evidence class: stores term, sentence, position, and confidence
  4. search_all(): collects ALL evidence, not only the first match
  5. Weighted Evidence Score (WES): a 0-1 score by amount and confidence
  6. Cell: all evidence plus derived metrics, exportable
  7. EvidenceReport: metrics, most frequent terms, INDETERMINATE breakdown
  - Portuguese accents are PRESERVED (NFC only, "não" != "nao")
  - Per-variable overrides (local_tipo, instrumento_crime, causa_mortis_indicada,
    uso_substancias)

Note: the metric names in this code (TSR_strict, etc.) predate the paper. In the
paper, TSR_strict is called the Support rate.

Usage:
    from evidence_score_v2 import run_evidence_score
    report = run_evidence_score(text_df, dfs_llms)
    report.summary()
    report.to_csv("outcomes.csv")
See run_validator.py for a command-line wrapper.

Requires:
    pip install pandas numpy openpyxl
================================================================================
"""

from __future__ import annotations

import json
import re
import unicodedata
import warnings
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).resolve().parent

LEXICON_PATH = PROJECT_ROOT / "lexicon_evidence_score.json"
OUTPUT_EXCEL = PROJECT_ROOT / "results_evidence_score_v2.xlsx"
OUTPUT_CSV   = PROJECT_ROOT / "results_evidence_score_v2_raw.csv"

MODEL_LABELS = {
    "df_gpt":     "GPT-5 Nano",
    "df_gemini":  "Gemini Flash 2.5",
    "df_claude1": "Claude Haiku 4.5",
    "df_claude2": "Claude Sonnet 4.6",
}

TARGET_VARIABLES = [
    "local_tipo",
    "instrumento_crime",
    "causa_mortis_indicada",
    "suspeito_identificado",
    "autoria_conhecida",
    "existencia_testemunhas",
    "intervencao_policial",
    "uso_substancias",
]

NULL_VALUES = {"null", "none", "desconhecido", "nan", "nao_informado", ""}

# Minimum number of words for a text to count as "informative"
MIN_WORDS_INFORMATIVE = 30

# Amount of evidence at which the WES reaches its maximum (diminishing returns)
WES_SATURATION = 5


# ══════════════════════════════════════════════════════════════════════════════
# 1. ENUMERATIONS
# ══════════════════════════════════════════════════════════════════════════════

class Confidence(str, Enum):
    HIGH   = "high"    # High-specificity term (multi-word, 3+ words, or very specific)
    MEDIUM = "medium"  # Medium-specificity term (may overlap)
    LOW    = "low"     # Generic or contextual term (prone to false positives)
    NONE   = "none"


class Outcome(str, Enum):
    # ── Evaluable outcomes (in the TSR_strict denominator) ──────────────────
    CONFIRMED         = "confirmed"      # Textual evidence supports the extraction
    CONTRADICTION     = "contradiction"  # Text supports a value other than the extracted one
    OMISSION          = "omission"       # Model returned null but the text had the information

    # ── Non-evaluable outcomes (excluded from the TSR_strict denominator) ──
    NULL_OK           = "null_ok"        # Consistent null: the text has no information either

    # ── INDETERMINATE subtypes: WHY the cell could not be verified ──────────
    INDET_NO_SIGNAL   = "indet_no_signal"    # Text present but without lexicon vocabulary
    INDET_TEXT_VAGUE  = "indet_text_vague"   # Text too short/generic (<30 words)
    INDET_MULTI_VALUE = "indet_multi_value"  # Text mentions 2+ different values (ambiguity)
    INDET_NULL_SILENT = "indet_null_silent"  # Model returned null and the text says nothing useful


# Outcome groups used in the calculations
EVALUABLE_OUTCOMES = {Outcome.CONFIRMED, Outcome.CONTRADICTION, Outcome.OMISSION}

INDETERMINATE_OUTCOMES = {
    Outcome.INDET_NO_SIGNAL,
    Outcome.INDET_TEXT_VAGUE,
    Outcome.INDET_MULTI_VALUE,
    Outcome.INDET_NULL_SILENT,
}

# Binary score: 1 = correct, 0 = error, NaN = not evaluable
OUTCOME_SCORE = {
    Outcome.CONFIRMED:         1.0,
    Outcome.NULL_OK:           1.0,
    Outcome.CONTRADICTION:     0.0,
    Outcome.OMISSION:          0.0,
    Outcome.INDET_NO_SIGNAL:   float("nan"),
    Outcome.INDET_TEXT_VAGUE:  float("nan"),
    Outcome.INDET_MULTI_VALUE: float("nan"),
    Outcome.INDET_NULL_SILENT: float("nan"),
}

# Confidence weights for the Weighted Evidence Score
CONFIDENCE_WEIGHTS = {
    Confidence.HIGH:   1.0,
    Confidence.MEDIUM: 0.6,
    Confidence.LOW:    0.3,
    Confidence.NONE:   0.0,
}


# ══════════════════════════════════════════════════════════════════════════════
# 2. DATA CLASSES
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class Evidence:
    """
    A single piece of textual evidence: the term, the full sentence,
    its position in the text, and its confidence level.
    """
    term:       str            # Lexicon term that matched
    confidence: Confidence     # Confidence level of the term
    category:   str            # Lexicon value (e.g. "via_publica")
    sentence:   str            # Full sentence in which the term appeared
    position:   int            # Start position (in characters) in the text
    char_end:   int            # End position in the text

    @property
    def weight(self) -> float:
        return CONFIDENCE_WEIGHTS.get(self.confidence, 0.0)

    def to_dict(self) -> dict:
        return {
            "term":       self.term,
            "confidence": self.confidence.value,
            "category":   self.category,
            "sentence":   self.sentence[:200],   # truncated for Excel
            "position":   self.position,
        }


@dataclass
class Cell:
    """
    Full result of validating one cell (document x variable x model),
    with all the evidence and derived metrics.
    """
    num_mp:   int
    model:    str
    variable: str
    extracted: Optional[str]
    outcome:   Outcome

    # All the evidence collected
    support_evidences: list[Evidence] = field(default_factory=list)
    contra_evidences:  list[Evidence] = field(default_factory=list)

    # Derived metrics (computed when the Cell is created)
    n_support:         int   = 0
    n_contra:          int   = 0
    evidence_strength: float = 0.0   # 0-1, strength of the supporting evidence
    wes:               float = float("nan")  # Weighted Evidence Score 0-1

    notes: str = ""

    def __post_init__(self):
        """Compute derived metrics on creation."""
        self.n_support = len(self.support_evidences)
        self.n_contra  = len(self.contra_evidences)
        self.evidence_strength = self._calc_strength(self.support_evidences)
        self.wes = self._calc_wes()

    def _calc_strength(self, evidences: list[Evidence]) -> float:
        """Normalized strength: min(total_weight / WES_SATURATION, 1.0)"""
        if not evidences:
            return 0.0
        total = sum(e.weight for e in evidences)
        return min(1.0, total / WES_SATURATION)

    def _calc_wes(self) -> float:
        """
        Weighted Evidence Score (WES).
        Combines support and contradiction into a continuous 0-1 score.

        WES = support_weight / (support_weight + contra_weight)

        Interpretation:
          1.0 → only supporting evidence, no contradiction
          0.5 → balanced evidence in both directions (genuinely ambiguous)
          0.0 → only contradicting evidence
          NaN → no evidence at all (indeterminate)
        """
        sup_w  = sum(e.weight for e in self.support_evidences)
        con_w  = sum(e.weight for e in self.contra_evidences)
        total  = sup_w + con_w
        if total == 0:
            return float("nan")
        return round(sup_w / total, 4)

    @property
    def score_binary(self) -> float:
        """Binary score (0/1/NaN) for TSR_strict."""
        return OUTCOME_SCORE.get(self.outcome, float("nan"))

    @property
    def is_indeterminate(self) -> bool:
        return self.outcome in INDETERMINATE_OUTCOMES

    @property
    def best_support_sentence(self) -> Optional[str]:
        """Sentence with the strongest supporting evidence."""
        if self.support_evidences:
            return self.support_evidences[0].sentence
        return None

    @property
    def best_contra_sentence(self) -> Optional[str]:
        """Sentence with the strongest contradicting evidence."""
        if self.contra_evidences:
            return self.contra_evidences[0].sentence
        return None

    def to_dict(self) -> dict:
        """Serialize to a flat dict for a DataFrame."""
        return {
            "num_mp":               self.num_mp,
            "model":                self.model,
            "variable":             self.variable,
            "extracted":            self.extracted,
            "outcome":              self.outcome.value,
            "score_binary":         self.score_binary,
            "wes":                  self.wes if not (isinstance(self.wes, float)
                                                     and np.isnan(self.wes)) else None,
            "n_support":            self.n_support,
            "n_contra":             self.n_contra,
            "evidence_strength":    round(self.evidence_strength, 4),
            "best_support_term":    self.support_evidences[0].term
                                    if self.support_evidences else None,
            "best_support_conf":    self.support_evidences[0].confidence.value
                                    if self.support_evidences else None,
            "best_support_sentence": self.best_support_sentence,
            "best_contra_term":     self.contra_evidences[0].term
                                    if self.contra_evidences else None,
            "best_contra_sentence": self.best_contra_sentence,
            "notes":                self.notes,
        }


# ══════════════════════════════════════════════════════════════════════════════
# 3. TEXT NORMALIZATION
# ══════════════════════════════════════════════════════════════════════════════

# Portuguese letters (with accents) used for regex word boundaries
_PT_CHARS = "a-záàâãéêíóôõúüçA-ZÁÀÂÃÉÊÍÓÔÕÚÜÇ"
_WORD_BOUNDARY_PATTERN = r"(?<![" + _PT_CHARS + r"0-9]){term}(?![" + _PT_CHARS + r"0-9])"


def normalize_text(text: str) -> str:
    """
    Normalize Portuguese text for lexical search.

    Strategy: Unicode NFC + lowercase + collapse whitespace.
    Accents are KEPT because:
      - "não" != "nao" (critical for negation detection)
      - The lexicon uses accented terms as they appear in the documents
      - Removing accents would create false positives ("cao" would match "cão")
    """
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFC", text)
    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_value(val) -> Optional[str]:
    """Normalize a value extracted by an LLM. Returns None if empty/null."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    s = str(val).strip().lower()
    return None if s in NULL_VALUES else s


def is_null(val: Optional[str]) -> bool:
    return val is None or val.strip().lower() in NULL_VALUES


# ══════════════════════════════════════════════════════════════════════════════
# 4. LEXICON LOADING WITH PRE-COMPILED REGEX PATTERNS
# ══════════════════════════════════════════════════════════════════════════════

_CONFIDENCE_MAP = {
    # High specificity
    "alta_especificidade":      Confidence.HIGH,
    "contexto_confirmatorio":   Confidence.HIGH,
    "autoria_confirmada":       Confidence.HIGH,
    "causa_especificada":       Confidence.HIGH,
    "documentacao_pericial":    Confidence.HIGH,
    "causa_clinica_especifica": Confidence.HIGH,
    "intervencao_ativa_direta": Confidence.HIGH,
    "identificacao_direta":     Confidence.HIGH,
    "negacao_explicita":        Confidence.HIGH,
    "nao_identificado":         Confidence.HIGH,
    "autoria_desconhecida":     Confidence.HIGH,
    "ausencia_confirmada":      Confidence.HIGH,
    "sem_intervencao":          Confidence.HIGH,
    "causa_nao_determinada":    Confidence.HIGH,
    "documentacao_pendente":    Confidence.HIGH,
    # Medium specificity
    "media_especificidade":     Confidence.MEDIUM,
    "identificacao_formal":     Confidence.MEDIUM,
    "identificacao_informal":   Confidence.MEDIUM,
    "confissao":                Confidence.MEDIUM,
    "flagrante_indiciamento":   Confidence.MEDIUM,
    "presenca_no_fato":         Confidence.MEDIUM,
    "depoimento_relevante":     Confidence.MEDIUM,
    "fuga":                     Confidence.MEDIUM,
    "intervencao_no_momento":   Confidence.MEDIUM,
    "flagrante_com_confronto":  Confidence.MEDIUM,
    "registro_posterior":       Confidence.MEDIUM,
    "local_ermo":               Confidence.MEDIUM,
    "causa_clinica_especifica": Confidence.MEDIUM,
    # Low specificity
    "termos_gerais_com_cautela": Confidence.LOW,
}


def _build_regex(term: str) -> re.Pattern:
    """
    Compile a word-boundary regex for Portuguese.

    A plain substring test ("term in text") would match inside other words:
      "bar" inside "barro", "embargo", "embarrado"

    Negative lookahead/lookbehind with the full Portuguese alphabet make
    "bar" match only when surrounded by non-letters.
    """
    escaped = re.escape(term)
    pattern = (
        r"(?<![" + _PT_CHARS + r"0-9])"
        + escaped
        + r"(?![" + _PT_CHARS + r"0-9])"
    )
    return re.compile(pattern, re.IGNORECASE)


# ══════════════════════════════════════════════════════════════════════════════
# 4b. MORPHOLOGICAL EXPANSION (plural / gender): deterministic rules, no ML
# ══════════════════════════════════════════════════════════════════════════════
# Lemmatization with spaCy (pt_core_news_sm) was tried first, to handle the
# singular/plural/gender forms that word-boundary matching misses (e.g.
# "disparo" does not match "disparos"). It made the results worse and added
# new false positives, because lemmatization depends on sentence context: the
# same word lemmatized in isolation (as a lexicon term) and inside a sentence
# (as it appears in a document) can get different lemmas ("facada" -> "facar"
# in isolation, but "facada" in context).
#
# The rules below are deterministic (always the same result, independent of
# context). Terms with LOW confidence (subcategory "termos_gerais_com_cautela")
# are excluded: they are generic or ambiguous by design, and expanding them
# would amplify that risk (real case: "tóxico" -> "tóxicos" produced a false
# positive in a poisoning report unrelated to drugs).

PT_FUNCTION_WORDS = {
    "de", "da", "do", "das", "dos", "em", "na", "no", "nas", "nos",
    "por", "pelo", "pela", "pelos", "pelas", "com", "sem", "para",
    "a", "o", "as", "os", "e", "ou", "à", "às", "que",
}


def _pluralize_word(w: str) -> Optional[str]:
    if w.endswith("ão"):
        return w[:-2] + "ões"
    if w.endswith(("r", "z")):
        return w + "es"
    if w.endswith("m"):
        return w[:-1] + "ns"
    if w.endswith(("s", "x")):
        return None
    return w + "s"


def _singularize_word(w: str) -> Optional[str]:
    if w.endswith("ões"):
        return w[:-3] + "ão"
    if w.endswith(("ães", "ãos")):
        return w[:-3] + "ão"
    if w.endswith("ns"):
        return w[:-2] + "m"
    if w.endswith(("res", "zes")):
        return w[:-2]
    if w.endswith("s") and len(w) > 1:
        return w[:-1]
    return None


def _gender_variants_word(w: str) -> set[str]:
    """Only reliable participle/adjective suffixes (avoids changing nouns
    that merely end in -o/-a, e.g. "carro" must not become "carra")."""
    out: set[str] = set()
    if w.endswith("ado"):
        out.add(w[:-1] + "a")
    if w.endswith("ada"):
        out.add(w[:-1] + "o")
    if w.endswith("ido"):
        out.add(w[:-1] + "a")
    if w.endswith("ida"):
        out.add(w[:-1] + "o")
    if w.endswith("ário"):
        out.add(w[:-2] + "ia")
    if w.endswith("ária"):
        out.add(w[:-2] + "io")
    return out


def _expand_term(term: str) -> set[str]:
    """Generate plural/singular variants (agreeing across the whole phrase,
    leaving prepositions/articles unchanged) and gender variants (last word
    only, safe suffixes)."""
    words = term.split()
    variants: set[str] = set()

    plural_words = [w if w in PT_FUNCTION_WORDS else (_pluralize_word(w) or w) for w in words]
    if plural_words != words:
        variants.add(" ".join(plural_words))

    singular_words = [w if w in PT_FUNCTION_WORDS else (_singularize_word(w) or w) for w in words]
    if singular_words != words:
        variants.add(" ".join(singular_words))

    for gv in _gender_variants_word(words[-1]):
        variants.add(" ".join(words[:-1] + [gv]))

    variants.discard(term)
    return variants


def expand_entries(entries: list[tuple[str, Confidence]]) -> list[tuple[str, Confidence]]:
    """Add automatic morphological variants to the (term, confidence) list
    loaded from the JSON. LOW terms (generic/risky) are excluded so as not
    to amplify their ambiguity."""
    existing_terms = {t for t, _ in entries}
    expanded = list(entries)
    for term, conf in entries:
        if conf == Confidence.LOW:
            continue
        for variant in _expand_term(term):
            if variant not in existing_terms:
                existing_terms.add(variant)
                expanded.append((variant, conf))
    return expanded


def load_lexicon(path: Path) -> dict[str, dict[str, list[tuple[re.Pattern, str, Confidence]]]]:
    """
    Load the JSON, expand the terms morphologically (plural/gender), and
    convert it into a structure of pre-compiled regex patterns.

    Resulting structure:
        lexicon[variable][value] = [
            (compiled_pattern, original_term, Confidence),
            ...
        ]
    Sorted from longest to shortest term (most specific first).
    """
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)

    lexicon: dict[str, dict[str, list[tuple[re.Pattern, str, Confidence]]]] = {}

    for variable, var_body in raw.items():
        if variable.startswith("_"):
            continue
        lexicon[variable] = {}

        for value, val_body in var_body.items():
            if value.startswith("_"):
                continue

            entries: list[tuple[str, Confidence]] = []

            if isinstance(val_body, list):
                entries = [(t, Confidence.HIGH) for t in val_body]
            elif isinstance(val_body, dict):
                for subcat, subterms in val_body.items():
                    if subcat.startswith("_") or not isinstance(subterms, list):
                        continue
                    conf = _CONFIDENCE_MAP.get(subcat, Confidence.MEDIUM)
                    entries += [(t, conf) for t in subterms]

            # Morphological expansion (plural/gender), excluding LOW terms
            entries = expand_entries(entries)

            # Sort: longest first (avoids partial matches)
            entries.sort(key=lambda x: len(x[0]), reverse=True)

            # Compile regex patterns
            lexicon[variable][value] = [
                (_build_regex(term), term, conf)
                for term, conf in entries
            ]

    return lexicon


# ══════════════════════════════════════════════════════════════════════════════
# 5. NEGATION DETECTOR
# ══════════════════════════════════════════════════════════════════════════════

_NEGATION_WORDS = {
    "não", "nem", "jamais", "nunca", "nenhum", "nenhuma",
    "tampouco", "sequer", "impossível", "sem", "ausência", "falta",
    "negativo", "negativa", "negativos", "negativas",
}
_NEGATION_PHRASES = [
    "não há", "não houve", "não foi", "não foram",
    "não se verificou", "não se constatou", "não havia",
    "ausência de", "falta de", "inexistência de",
]

_NEGATION_WINDOW = 6  # words before the match to examine. A window of 10 was
                      # tried to catch a real case ("... negativo para agentes
                      # tóxicos rotineiramente pesquisados, inclusive álcool
                      # etílico", 7 words between "negativo" and "álcool"), but
                      # it caused 2 real false negatives: a "não" from an
                      # earlier, unrelated clause was attached to a later term.
                      # Reverted: the 7-word case is kept as a known limitation
                      # rather than risking new false negatives without
                      # clause parsing.
_PUNCT_STRIP = ".,;:!?\"'()[]{}«»"  # punctuation attached to a word (e.g. a
                                    # quote before "não") broke the exact
                                    # comparison with _NEGATION_WORDS


def _extract_sentence(text: str, pos_start: int, pos_end: int) -> str:
    """
    Extract the sentence containing the term at [pos_start, pos_end],
    using the previous and next sentence delimiters.
    """
    # Left boundary: last . ; ! ? before the match
    left = max(0, text.rfind(".", 0, pos_start),
               text.rfind(";", 0, pos_start),
               text.rfind("!", 0, pos_start),
               text.rfind("?", 0, pos_start))
    if left > 0:
        left += 1  # skip the delimiter

    # Right boundary: first . ; ! ? after the match
    right_candidates = [
        text.find(".", pos_end), text.find(";", pos_end),
        text.find("!", pos_end), text.find("?", pos_end),
    ]
    right_candidates = [c for c in right_candidates if c != -1]
    right = min(right_candidates) if right_candidates else len(text)

    return text[left:right].strip()


def is_negated(text: str, term: str, pos: int) -> bool:
    """
    Check whether the term at position `pos` is in a negated context.
    Examines the NEGATION_WINDOW words immediately before it, within the
    same sentence.
    """
    # Text of the same sentence up to the term
    sent_start = max(
        0,
        text.rfind(".", 0, pos) + 1,
        text.rfind(";", 0, pos) + 1,
    )
    before = text[sent_start:pos]
    words_before = [w.strip(_PUNCT_STRIP) for w in before.split()[-_NEGATION_WINDOW:]]
    window = " ".join(words_before)

    # Check negation words
    if any(neg in words_before for neg in _NEGATION_WORDS):
        return True

    # Check negation phrases
    if any(phrase in window for phrase in _NEGATION_PHRASES):
        return True

    return False


# ══════════════════════════════════════════════════════════════════════════════
# 6. SEARCH: COLLECT ALL THE EVIDENCE
# ══════════════════════════════════════════════════════════════════════════════

def search_all(
    text_norm: str,
    lexicon:   dict,
    variable:  str,
    value:     str,
    skip_negation: bool = False,
) -> list[Evidence]:
    """
    Collect ALL the evidence for (variable, value) in the text, sorted by
    descending confidence and then by position.
    """
    evidences: list[Evidence] = []
    seen_positions: set[int] = set()

    for pattern, term, conf in lexicon.get(variable, {}).get(value, []):
        for match in pattern.finditer(text_norm):
            pos = match.start()

            # Avoid duplicates at overlapping positions
            if any(abs(pos - s) < 3 for s in seen_positions):
                continue

            # Check negation (only for non-HIGH terms)
            if not skip_negation and conf != Confidence.HIGH:
                if is_negated(text_norm, term, pos):
                    continue

            seen_positions.add(pos)
            sentence = _extract_sentence(text_norm, pos, match.end())

            evidences.append(Evidence(
                term=term,
                confidence=conf,
                category=value,
                sentence=sentence,
                position=pos,
                char_end=match.end(),
            ))

    # Sort: HIGH first, then by position in the text
    evidences.sort(key=lambda e: (
        {"high": 0, "medium": 1, "low": 2}.get(e.confidence.value, 3),
        e.position
    ))
    return evidences


def search_any_value(
    text_norm: str,
    lexicon:   dict,
    variable:  str,
    exclude:   set[str] | None = None,
) -> list[Evidence]:
    """
    Search for evidence of ANY concrete value of the variable.
    Used when the model returned null/desconhecido.
    Returns all the evidence found for any value.
    """
    skip = (exclude or set()) | NULL_VALUES
    all_evidences: list[Evidence] = []

    for value in lexicon.get(variable, {}):
        if value in skip:
            continue
        evs = search_all(text_norm, lexicon, variable, value)
        all_evidences.extend(evs)

    # Global sort
    all_evidences.sort(key=lambda e: (
        {"high": 0, "medium": 1, "low": 2}.get(e.confidence.value, 3),
        e.position
    ))
    return all_evidences


def search_other_values(
    text_norm:       str,
    lexicon:         dict,
    variable:        str,
    extracted_val: str,
) -> list[Evidence]:
    """
    Search for evidence of values OTHER than the extracted one.
    Used to detect contradictions.
    Returns only HIGH or MEDIUM confidence evidence.
    """
    all_contra: list[Evidence] = []

    for value in lexicon.get(variable, {}):
        if value == extracted_val or value in NULL_VALUES:
            continue
        evs = search_all(text_norm, lexicon, variable, value)
        # Only meaningful contradictions (not LOW confidence)
        evs = [e for e in evs if e.confidence != Confidence.LOW]
        all_contra.extend(evs)

    all_contra.sort(key=lambda e: (
        {"high": 0, "medium": 1, "low": 2}.get(e.confidence.value, 3),
        e.position
    ))
    return all_contra


# ══════════════════════════════════════════════════════════════════════════════
# 7. INDETERMINATE CLASSIFICATION
# ══════════════════════════════════════════════════════════════════════════════

def classify_indeterminate(
    text_norm: str,
    variable:  str,
    val_norm:  Optional[str],
    lexicon:   dict,
) -> Outcome:
    """
    Determine the specific reason why a cell is indeterminate.

    Subtypes:
      INDET_TEXT_VAGUE   → text under 30 words, not enough to verify
      INDET_MULTI_VALUE  → text mentions 2+ different values (genuine ambiguity)
      INDET_NULL_SILENT  → model returned null and the text has no signal either
      INDET_NO_SIGNAL    → text has content but the lexicon does not cover it
    """
    # Text too short
    word_count = len(text_norm.split())
    if word_count < MIN_WORDS_INFORMATIVE:
        return Outcome.INDET_TEXT_VAGUE

    # Several values mentioned in the text
    values_with_evidence = set()
    for value in lexicon.get(variable, {}):
        if value in NULL_VALUES:
            continue
        evs = search_all(text_norm, lexicon, variable, value)
        # Count only HIGH or MEDIUM confidence evidence
        if any(e.confidence != Confidence.LOW for e in evs):
            values_with_evidence.add(value)

    if len(values_with_evidence) >= 2:
        return Outcome.INDET_MULTI_VALUE

    # Model returned null and the text has no signal
    if is_null(val_norm):
        return Outcome.INDET_NULL_SILENT

    # Text has content but the lexicon does not cover its vocabulary
    return Outcome.INDET_NO_SIGNAL


# ══════════════════════════════════════════════════════════════════════════════
# 8. CORE VALIDATION FUNCTION
# ══════════════════════════════════════════════════════════════════════════════

def validate_cell(
    num_mp:          int,
    model:           str,
    variable:        str,
    extracted_value, # raw value from the DataFrame (may be NaN, str, None)
    text_norm:       str,
    lexicon:         dict,
) -> Cell:
    """
    Main decision tree; returns a Cell with all the evidence.

    Tree:
        is the value null/desconhecido?
        ├── YES → search for evidence of any concrete value
        │         ├── evidence found → OMISSION
        │         └── none           → NULL_OK (or an INDETERMINATE subtype)
        └── NO  → search for support of the extracted value
                  ├── support found → CONFIRMED
                  └── none          → search for contradiction
                                    ├── contradiction found → CONTRADICTION
                                    └── none                → INDETERMINATE (subtype)
    """
    val_norm  = normalize_value(extracted_value)
    base_args = dict(num_mp=num_mp, model=model, variable=variable,
                     extracted=extracted_value)

    # ── NULL BRANCH ────────────────────────────────────────────────────────
    if is_null(val_norm):
        any_evs = search_any_value(text_norm, lexicon, variable)

        if any_evs:
            # Evidence found → the model missed available information
            return Cell(
                **base_args,
                outcome=Outcome.OMISSION,
                support_evidences=any_evs,
                notes=f"Text has {len(any_evs)} evidence(s) of "
                      f"'{any_evs[0].category}' (best: '{any_evs[0].term}'); "
                      f"model returned null/desconhecido",
            )

        # No evidence → determine the indeterminate subtype
        indet_type = classify_indeterminate(text_norm, variable, val_norm, lexicon)
        if indet_type == Outcome.INDET_TEXT_VAGUE:
            return Cell(**base_args, outcome=Outcome.INDET_TEXT_VAGUE,
                        notes="Text too short to verify")
        if indet_type == Outcome.INDET_MULTI_VALUE:
            return Cell(**base_args, outcome=Outcome.INDET_MULTI_VALUE,
                        notes="Text mentions multiple values (ambiguous)")

        return Cell(**base_args, outcome=Outcome.NULL_OK,
                    notes="No textual evidence; null/desconhecido is correct")

    # ── CONCRETE-VALUE BRANCH ──────────────────────────────────────────────
    # Search for ALL the supporting evidence
    sup_evs = search_all(text_norm, lexicon, variable, val_norm)

    if sup_evs:
        # Also search for contradictions (to compute the WES)
        con_evs = search_other_values(text_norm, lexicon, variable, val_norm)
        return Cell(
            **base_args,
            outcome=Outcome.CONFIRMED,
            support_evidences=sup_evs,
            contra_evidences=con_evs,
            notes=f"Confirmed: {len(sup_evs)} support evidence(s), "
                  f"best='{sup_evs[0].term}' [{sup_evs[0].confidence.value}]"
                  + (f"; {len(con_evs)} contradicting evidence(s)" if con_evs else ""),
        )

    # No support → search for contradiction
    con_evs = search_other_values(text_norm, lexicon, variable, val_norm)
    if con_evs:
        return Cell(
            **base_args,
            outcome=Outcome.CONTRADICTION,
            contra_evidences=con_evs,
            notes=f"Contradiction: text supports '{con_evs[0].category}' "
                  f"(term: '{con_evs[0].term}') instead of '{val_norm}'; "
                  f"{len(con_evs)} contradicting evidence(s)",
        )

    # No signal either way → INDETERMINATE with subtype
    indet_type = classify_indeterminate(text_norm, variable, val_norm, lexicon)
    return Cell(**base_args, outcome=indet_type,
                notes=f"Indeterminate ({indet_type.value}): "
                      f"no lexical evidence for '{val_norm}'")


# ══════════════════════════════════════════════════════════════════════════════
# 9. PER-VARIABLE OVERRIDES
# ══════════════════════════════════════════════════════════════════════════════

# Terms that only confirm a death, NOT that its cause is documented
_DEATH_ONLY_TERMS = {
    "faleceu", "veio a óbito", "foi a óbito", "óbito",
    "morte", "morreu", "morto", "morta", "vítima fatal",
}


def _validate_causa_mortis(
    num_mp: int, model: str, val_norm: Optional[str],
    text_norm: str, lexicon: dict, extracted_value,
) -> Cell:
    """
    Override for `causa_mortis_indicada`.

    Key rule: "faleceu", "morte", "óbito" confirm that someone died (always
    true in homicide investigations) but NOT that the CAUSE is documented.
    Confirming `sim` requires:
      - an autopsy report (laudo de necropsia)
      - "causa mortis" / "causa da morte"
      - a specific clinical cause (traumatismo, hemorragia, etc.)
    """
    base = dict(num_mp=num_mp, model=model, variable="causa_mortis_indicada",
                extracted=extracted_value)

    if is_null(val_norm):
        # Search for documentation of the cause (excluding death-only terms)
        for pattern, term, conf in lexicon.get("causa_mortis_indicada", {}).get("sim", []):
            if term in _DEATH_ONLY_TERMS:
                continue
            for match in pattern.finditer(text_norm):
                sentence = _extract_sentence(text_norm, match.start(), match.end())
                ev = Evidence(term=term, confidence=conf, category="sim",
                              sentence=sentence, position=match.start(),
                              char_end=match.end())
                return Cell(**base, outcome=Outcome.OMISSION,
                            support_evidences=[ev],
                            notes=f"Causa mortis documented ('{term}') but model returned null")
        return Cell(**base, outcome=Outcome.NULL_OK,
                    notes="No causa mortis documentation found")

    if val_norm == "sim":
        evs = []
        for pattern, term, conf in lexicon.get("causa_mortis_indicada", {}).get("sim", []):
            if term in _DEATH_ONLY_TERMS:
                continue
            for match in pattern.finditer(text_norm):
                sentence = _extract_sentence(text_norm, match.start(), match.end())
                evs.append(Evidence(term=term, confidence=conf, category="sim",
                                    sentence=sentence, position=match.start(),
                                    char_end=match.end()))
        if evs:
            evs.sort(key=lambda e: ({"high":0,"medium":1,"low":2}.get(e.confidence.value,3),
                                    e.position))
            return Cell(**base, outcome=Outcome.CONFIRMED, support_evidences=evs,
                        notes=f"Causa mortis documented: {len(evs)} evidence(s), "
                              f"best='{evs[0].term}'")
        return Cell(**base,
                    outcome=classify_indeterminate(text_norm, "causa_mortis_indicada",
                                                  val_norm, lexicon),
                    notes="Death confirmed but no causa mortis documentation found")

    if val_norm == "nao":
        evs = search_all(text_norm, lexicon, "causa_mortis_indicada", "nao")
        if evs:
            return Cell(**base, outcome=Outcome.CONFIRMED, support_evidences=evs,
                        notes=f"Absence of causa mortis confirmed: '{evs[0].term}'")
        return Cell(**base,
                    outcome=classify_indeterminate(text_norm, "causa_mortis_indicada",
                                                  val_norm, lexicon),
                    notes="No explicit negation of causa mortis found")

    return Cell(**base,
                outcome=classify_indeterminate(text_norm, "causa_mortis_indicada",
                                              val_norm, lexicon),
                notes=f"Unexpected value: '{val_norm}'")


def _validate_uso_substancias(
    num_mp: int, model: str, val_norm: Optional[str],
    text_norm: str, lexicon: dict, extracted_value,
) -> Cell:
    """
    Override for `uso_substancias`.

    Special rules:
      `ambos`  → requires evidence of BOTH alcool AND drogas
      `nao`    → requires EXPLICIT negation (not just silence in the text)
      `null`   → searches for evidence of alcool/drogas/ambos (not of `nao`)
    """
    base = dict(num_mp=num_mp, model=model, variable="uso_substancias",
                extracted=extracted_value)

    if is_null(val_norm):
        any_evs = search_any_value(text_norm, lexicon, "uso_substancias",
                                   exclude={"nao"})
        if any_evs:
            return Cell(**base, outcome=Outcome.OMISSION,
                        support_evidences=any_evs,
                        notes=f"Substance use evidence found ('{any_evs[0].term}') "
                              f"but model returned null")
        return Cell(**base, outcome=Outcome.NULL_OK,
                    notes="No substance mention in text")

    if val_norm == "ambos":
        alc_evs  = search_all(text_norm, lexicon, "uso_substancias", "alcool")
        drug_evs = search_all(text_norm, lexicon, "uso_substancias", "drogas")

        if alc_evs and drug_evs:
            combined = alc_evs + drug_evs
            combined.sort(key=lambda e: ({"high":0,"medium":1,"low":2}
                                        .get(e.confidence.value,3), e.position))
            return Cell(**base, outcome=Outcome.CONFIRMED,
                        support_evidences=combined,
                        notes=f"Both confirmed: alcool='{alc_evs[0].term}', "
                              f"drogas='{drug_evs[0].term}'")

        if alc_evs or drug_evs:
            found = alc_evs if alc_evs else drug_evs
            missing = "drogas" if alc_evs else "alcool"
            return Cell(**base, outcome=Outcome.CONTRADICTION,
                        contra_evidences=found,
                        notes=f"Only '{found[0].category}' found ('{found[0].term}'); "
                              f"'{missing}' not found — 'ambos' not supported")

        return Cell(**base,
                    outcome=classify_indeterminate(text_norm, "uso_substancias",
                                                  val_norm, lexicon),
                    notes="No substance evidence for 'ambos'")

    # For alcool, drogas, nao → generic logic
    return validate_cell(num_mp, model, "uso_substancias", extracted_value,
                         text_norm, lexicon)


def _validate_local_tipo(
    num_mp: int, model: str, val_norm: Optional[str],
    text_norm: str, lexicon: dict, extracted_value,
) -> Cell:
    """
    Override for `local_tipo`.

    Special rule: CONTRADICTION only when the text has HIGH-specificity
    evidence of another value. Generic terms (MEDIUM/LOW) do not trigger a
    contradiction, which avoids false positives with "estabelecimento", "local".
    """
    base = dict(num_mp=num_mp, model=model, variable="local_tipo",
                extracted=extracted_value)

    if is_null(val_norm):
        any_evs = search_any_value(text_norm, lexicon, "local_tipo")
        if any_evs:
            return Cell(**base, outcome=Outcome.OMISSION,
                        support_evidences=any_evs,
                        notes=f"Location '{any_evs[0].category}' found "
                              f"('{any_evs[0].term}') but model returned null")
        return Cell(**base, outcome=Outcome.NULL_OK,
                    notes="No location evidence in text")

    # Support for the extracted value
    sup_evs = search_all(text_norm, lexicon, "local_tipo", val_norm)
    if sup_evs:
        con_evs = search_other_values(text_norm, lexicon, "local_tipo", val_norm)
        return Cell(**base, outcome=Outcome.CONFIRMED,
                    support_evidences=sup_evs, contra_evidences=con_evs,
                    notes=f"Confirmed: {len(sup_evs)} evidence(s), "
                          f"best='{sup_evs[0].term}' [{sup_evs[0].confidence.value}]")

    # Contradiction: only with HIGH-specificity evidence
    strong_contra: list[Evidence] = []
    for value in lexicon.get("local_tipo", {}):
        if value == val_norm or value in NULL_VALUES:
            continue
        evs = search_all(text_norm, lexicon, "local_tipo", value)
        strong_contra.extend(e for e in evs if e.confidence == Confidence.HIGH)

    if strong_contra:
        strong_contra.sort(key=lambda e: e.position)
        return Cell(**base, outcome=Outcome.CONTRADICTION,
                    contra_evidences=strong_contra,
                    notes=f"Strong contradiction: '{strong_contra[0].category}' "
                          f"(term: '{strong_contra[0].term}')")

    return Cell(**base,
                outcome=classify_indeterminate(text_norm, "local_tipo",
                                              val_norm, lexicon),
                notes="No location evidence found")

def _validate_instrumento_crime(
    num_mp: int, model: str, val_norm: Optional[str],
    text_norm: str, lexicon: dict, extracted_value,
) -> Cell:
    """
    Override for `instrumento_crime`.

    Special rule: CONTRADICTION only when the text has HIGH-specificity
    evidence of another value (same pattern as `local_tipo`). The `veiculo`
    category in particular has several generic MEDIUM terms ("veículo",
    "carro", "caminhão", "bicicleta") that often appear incidentally (the
    victim taken to hospital, a traffic accident mentioned in passing, a
    work accident with a truck) without being the crime instrument, which
    produced false contradictions.
    """
    base = dict(num_mp=num_mp, model=model, variable="instrumento_crime",
                extracted=extracted_value)

    if is_null(val_norm):
        any_evs = search_any_value(text_norm, lexicon, "instrumento_crime")
        if any_evs:
            return Cell(**base, outcome=Outcome.OMISSION,
                        support_evidences=any_evs,
                        notes=f"Instrument '{any_evs[0].category}' found "
                              f"('{any_evs[0].term}') but model returned null")
        return Cell(**base, outcome=Outcome.NULL_OK,
                    notes="No instrument evidence in text")

    # Support for the extracted value
    sup_evs = search_all(text_norm, lexicon, "instrumento_crime", val_norm)
    if sup_evs:
        con_evs = search_other_values(text_norm, lexicon, "instrumento_crime", val_norm)
        return Cell(**base, outcome=Outcome.CONFIRMED,
                    support_evidences=sup_evs, contra_evidences=con_evs,
                    notes=f"Confirmed: {len(sup_evs)} evidence(s), "
                          f"best='{sup_evs[0].term}' [{sup_evs[0].confidence.value}]")

    # Contradiction: only with HIGH-specificity evidence
    strong_contra: list[Evidence] = []
    for value in lexicon.get("instrumento_crime", {}):
        if value == val_norm or value in NULL_VALUES:
            continue
        evs = search_all(text_norm, lexicon, "instrumento_crime", value)
        strong_contra.extend(e for e in evs if e.confidence == Confidence.HIGH)

    if strong_contra:
        strong_contra.sort(key=lambda e: e.position)
        return Cell(**base, outcome=Outcome.CONTRADICTION,
                    contra_evidences=strong_contra,
                    notes=f"Strong contradiction: '{strong_contra[0].category}' "
                          f"(term: '{strong_contra[0].term}')")

    return Cell(**base,
                outcome=classify_indeterminate(text_norm, "instrumento_crime",
                                              val_norm, lexicon),
                notes="No instrument evidence found")


# Override registry
OVERRIDES: dict[str, callable] = {
    "causa_mortis_indicada": _validate_causa_mortis,
    "uso_substancias":       _validate_uso_substancias,
    "local_tipo":            _validate_local_tipo,
    "instrumento_crime":     _validate_instrumento_crime,
}


def validate_cell_dispatch(
    num_mp: int, model: str, variable: str,
    extracted_value, text_norm: str, lexicon: dict,
) -> Cell:
    """
    Single entry point. Uses the override if one exists, otherwise the
    generic function.
    """
    val_norm = normalize_value(extracted_value)

    if variable in OVERRIDES:
        return OVERRIDES[variable](num_mp, model, val_norm,
                                   text_norm, lexicon, extracted_value)
    return validate_cell(num_mp, model, variable, extracted_value,
                         text_norm, lexicon)


# ══════════════════════════════════════════════════════════════════════════════
# 10. MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def build_text_lookup(
    text_df:  pd.DataFrame,
    id_col:   str = "NumMP",
    text_col: str = "TextP",
) -> dict[int, str]:
    """
    Build a {document id → normalized text} dictionary from text_df.
    Uses TextP (preprocessed text), falling back to Text if TextP is empty.
    """
    lookup = {}
    for _, row in text_df.iterrows():
        num  = int(row[id_col])
        text = row.get(text_col, "") or row.get("Text", "") or ""
        lookup[num] = normalize_text(str(text))
    return lookup


def run_evidence_score(
    text_df:      pd.DataFrame,
    dfs_llms:     dict[str, pd.DataFrame],
    lexicon_path: Path = LEXICON_PATH,
    id_col:       str  = "NumMP",
) -> "EvidenceReport":
    """
    Main pipeline. Three loops: model → document → variable.

    Args:
        text_df:      DataFrame with columns NumMP | Text | TextP
                      (NumMP is the integer document id)
        dfs_llms:     {"df_gpt": df, "df_gemini": df, "df_claude1": df, "df_claude2": df}
        lexicon_path: path to the lexicon JSON
        id_col:       document id column

    Returns:
        EvidenceReport with all the Cells and analysis methods
    """
    print("Loading lexicon (with pre-compiled regex patterns)...")
    lexicon = load_lexicon(lexicon_path)
    n_patterns = sum(
        len(vals) for var in lexicon.values() for vals in var.values()
    )
    print(f"  {len(lexicon)} variables, {n_patterns} compiled patterns")

    print("Building text lookup (using TextP)...")
    texts = build_text_lookup(text_df, id_col=id_col, text_col="TextP")
    print(f"  {len(texts)} documents loaded")

    all_cells: list[Cell] = []

    for df_name, df in dfs_llms.items():
        model_label = MODEL_LABELS.get(df_name, df_name)
        print(f"\n  Evaluating {model_label}...")

        df_idx = df.set_index(id_col) if id_col in df.columns else df
        n_cells = 0

        for num_mp, row in df_idx.iterrows():
            text_norm = texts.get(int(num_mp), "")
            if not text_norm:
                print(f"    WARNING: no text found for NumMP={num_mp}")
                continue

            for var in TARGET_VARIABLES:
                if var not in row.index:
                    continue
                cell = validate_cell_dispatch(
                    num_mp          = int(num_mp),
                    model           = model_label,
                    variable        = var,
                    extracted_value = row[var],
                    text_norm       = text_norm,
                    lexicon         = lexicon,
                )
                all_cells.append(cell)
                n_cells += 1

        print(f"    {n_cells} cells evaluated")

    print(f"\nTotal cells: {len(all_cells)}")
    return EvidenceReport(all_cells)


# ══════════════════════════════════════════════════════════════════════════════
# 11. REPORT AND METRICS
# ══════════════════════════════════════════════════════════════════════════════

class EvidenceReport:
    """
    Holds all the Cells and exposes metrics, tables, and exports.

    Main metrics:
    ─────────────
    TSR_strict     = confirmed / (confirmed + contradiction + omission)
                     Only evaluable cells in the denominator.
                     Called the Support rate in the paper.

    TSR_inclusive  = confirmed / total_cells
                     Penalizes indeterminate cells (not used in the paper).

    Omission_rate  = omission / total_cells
                     How often the model misses available information.

    Coverage       = evaluable / total_cells
                     Share of cells the lexicon can verify.

    WES_mean       = mean Weighted Evidence Score (cells with a WES only)

    Other outputs:
    ──────────────
    indeterminate_breakdown → distribution of the 4 indeterminate subtypes
    top_terms               → most frequent terms per variable
    """

    def __init__(self, cells: list[Cell]):
        self.cells = cells
        self.df    = pd.DataFrame([c.to_dict() for c in cells])

    # ── Main metrics ──────────────────────────────────────────────────────────

    def metrics_by_model_variable(self) -> pd.DataFrame:
        """Long table: one row per (model, variable) with all the metrics."""
        records = []
        for (model, var), grp in self.df.groupby(["model", "variable"]):
            n      = len(grp)
            counts = grp["outcome"].value_counts().to_dict()

            n_conf  = counts.get("confirmed",    0)
            n_cont  = counts.get("contradiction", 0)
            n_omis  = counts.get("omission",      0)
            n_nullok= counts.get("null_ok",        0)
            n_ind   = sum(counts.get(o.value, 0) for o in INDETERMINATE_OUTCOMES)
            eval_   = n_conf + n_cont + n_omis

            wes_vals = grp["wes"].dropna()

            records.append({
                "model":            model,
                "variable":         var,
                "n_total":          n,
                "n_confirmed":      n_conf,
                "n_contradiction":  n_cont,
                "n_omission":       n_omis,
                "n_null_ok":        n_nullok,
                "n_indeterminate":  n_ind,
                "tsr_strict":       round(n_conf / eval_, 4) if eval_ > 0 else np.nan,
                "tsr_inclusive":    round(n_conf / n,    4) if n    > 0 else np.nan,
                "omission_rate":    round(n_omis / n,    4) if n    > 0 else np.nan,
                "coverage":         round(eval_  / n,    4) if n    > 0 else np.nan,
                "wes_mean":         round(wes_vals.mean(), 4) if len(wes_vals) > 0 else np.nan,
                "avg_n_support":    round(grp["n_support"].mean(), 2),
                "avg_n_contra":     round(grp["n_contra"].mean(), 2),
            })
        return pd.DataFrame(records)

    def global_tsr(self) -> pd.DataFrame:
        """Global TSR per model (mean across variables)."""
        m = self.metrics_by_model_variable()
        return (
            m.groupby("model")[[
                "tsr_strict", "tsr_inclusive", "omission_rate",
                "coverage", "wes_mean", "avg_n_support"
            ]]
            .mean()
            .round(4)
            .sort_values("tsr_strict", ascending=False)
            .rename(columns={
                "tsr_strict":    "TSR_strict",
                "tsr_inclusive": "TSR_inclusive",
                "omission_rate": "Omission_rate",
                "coverage":      "Coverage",
                "wes_mean":      "WES_mean",
                "avg_n_support": "Avg_evidences_per_confirmed",
            })
        )

    def pivot(self, metric: str = "tsr_strict") -> pd.DataFrame:
        """Pivot table: rows = variable, columns = model."""
        return (
            self.metrics_by_model_variable()
                .pivot(index="variable", columns="model", values=metric)
                .round(4)
        )

    # ── Additional analyses ───────────────────────────────────────────────────

    def indeterminate_breakdown(self) -> pd.DataFrame:
        """
        Distribution of the 4 INDETERMINATE subtypes per model, i.e. why
        cells could not be verified.
        """
        indet_df = self.df[self.df["outcome"].str.startswith("indet_")]
        if indet_df.empty:
            return pd.DataFrame()

        breakdown = (
            indet_df.groupby(["model", "outcome"])
                    .size()
                    .unstack(fill_value=0)
        )
        # Add a total column and percentages
        breakdown["total_indet"] = breakdown.sum(axis=1)

        # Percentage of all the model's cells
        total_per_model = self.df.groupby("model").size()
        pct = breakdown.div(total_per_model, axis=0).round(4) * 100
        pct.columns = [f"{c}_pct" for c in pct.columns]

        return pd.concat([breakdown, pct], axis=1)

    def top_terms(self, n: int = 10) -> pd.DataFrame:
        """
        Top N lexicon terms most often found per variable. Useful to see
        which vocabulary dominates and which lexicon terms matter most for
        a corpus.
        """
        rows = []
        for cell in self.cells:
            for ev in cell.support_evidences:
                rows.append({
                    "variable":   cell.variable,
                    "outcome":    cell.outcome.value,
                    "term":       ev.term,
                    "confidence": ev.confidence.value,
                    "category":   ev.category,
                })
        if not rows:
            return pd.DataFrame()

        df_evs = pd.DataFrame(rows)
        return (
            df_evs[df_evs["outcome"] == "confirmed"]
                  .groupby(["variable", "term", "confidence"])
                  .size()
                  .reset_index(name="freq")
                  .sort_values(["variable", "freq"], ascending=[True, False])
                  .groupby("variable")
                  .head(n)
        )

    def wes_distribution(self) -> pd.DataFrame:
        """
        Distribution of the Weighted Evidence Score per model: how many
        cells have a high (0.8-1.0), medium (0.5-0.8), or low (<0.5) WES.
        """
        wes_df = self.df[self.df["wes"].notna()].copy()
        if wes_df.empty:
            return pd.DataFrame()

        def wes_bucket(w):
            if w >= 0.8:   return "high (0.8-1.0)"
            elif w >= 0.5: return "medium (0.5-0.8)"
            else:          return "low (<0.5)"

        wes_df["wes_bucket"] = wes_df["wes"].apply(wes_bucket)
        return (
            wes_df.groupby(["model", "wes_bucket"])
                  .size()
                  .unstack(fill_value=0)
        )

    def problem_cases(self, outcomes: list[str] | None = None) -> pd.DataFrame:
        """
        Cells with problematic outcomes (contradiction or omission), with the
        supporting/contradicting sentence for manual review.
        """
        targets = outcomes or ["contradiction", "omission"]
        return (
            self.df[self.df["outcome"].isin(targets)]
                .sort_values(["model", "variable", "outcome"])
                .reset_index(drop=True)
        )

    def outcome_distribution(self) -> pd.DataFrame:
        """Percentage distribution of all outcomes per model."""
        return (
            self.df.groupby(["model", "outcome"])
                   .size()
                   .unstack(fill_value=0)
                   .apply(lambda r: (r / r.sum()).round(4), axis=1)
        )

    # ── Printing ──────────────────────────────────────────────────────────────

    def summary(self):
        sep = "═" * 70
        print(f"\n{sep}")
        print("  EVIDENCE SCORE v2 — TEXTUAL SUPPORT RATE (TSR)")
        print(sep)

        print("\n📊  GLOBAL TSR PER MODEL")
        print(self.global_tsr().to_string())

        print("\n📋  TSR_strict PER VARIABLE × MODEL")
        print(self.pivot("tsr_strict").to_string())

        print("\n⚠️   OMISSION RATE PER VARIABLE × MODEL")
        print(self.pivot("omission_rate").to_string())

        print("\n🎯  WEIGHTED EVIDENCE SCORE (WES) PER VARIABLE × MODEL")
        print(self.pivot("wes_mean").to_string())

        print("\n🔍  OUTCOME DISTRIBUTION (%)")
        print(self.outcome_distribution().to_string())

        print("\n📌  INDETERMINATE BREAKDOWN")
        breakdown = self.indeterminate_breakdown()
        if not breakdown.empty:
            print(breakdown.to_string())
        else:
            print("  (no indeterminate cells)")

        print(f"\n{sep}\n")

    # ── Export ────────────────────────────────────────────────────────────────

    def to_excel(self, path: Path = OUTPUT_EXCEL):
        """
        Export to Excel, one sheet per table:
          Raw_cells               → one row per cell (with evidence sentence)
          Metrics_by_model_var    → all metrics per (model, variable)
          Global_TSR              → global metrics per model
          TSR_strict_pivot        → TSR_strict pivot table
          TSR_inclusive_pivot     → TSR_inclusive pivot table
          WES_pivot               → WES_mean pivot table
          Omission_pivot          → omission_rate pivot table
          Coverage_pivot          → coverage pivot table
          Indeterminate_breakdown → breakdown of the 4 indeterminate subtypes
          Top_terms               → most frequent terms per variable
          Problem_cases           → contradiction and omission cases for review
          WES_distribution        → WES buckets per model
          Outcome_distribution    → outcome percentages per model
        """
        m = self.metrics_by_model_variable()
        with pd.ExcelWriter(path, engine="openpyxl") as w:
            self.df.to_excel(w, sheet_name="Raw_cells", index=False)
            m.to_excel(w, sheet_name="Metrics_by_model_var", index=False)
            self.global_tsr().to_excel(w, sheet_name="Global_TSR")
            self.pivot("tsr_strict").to_excel(w, sheet_name="TSR_strict_pivot")
            self.pivot("tsr_inclusive").to_excel(w, sheet_name="TSR_inclusive_pivot")
            self.pivot("wes_mean").to_excel(w, sheet_name="WES_pivot")
            self.pivot("omission_rate").to_excel(w, sheet_name="Omission_pivot")
            self.pivot("coverage").to_excel(w, sheet_name="Coverage_pivot")

            bd = self.indeterminate_breakdown()
            if not bd.empty:
                bd.to_excel(w, sheet_name="Indeterminate_breakdown")

            tt = self.top_terms()
            if not tt.empty:
                tt.to_excel(w, sheet_name="Top_terms", index=False)

            self.problem_cases().to_excel(w, sheet_name="Problem_cases", index=False)

            wd = self.wes_distribution()
            if not wd.empty:
                wd.to_excel(w, sheet_name="WES_distribution")

            self.outcome_distribution().to_excel(w, sheet_name="Outcome_distribution")

        print(f"Excel exported → {path}")

    def to_csv(self, path: Path = OUTPUT_CSV):
        self.df.to_csv(path, index=False, encoding="utf-8-sig")
        print(f"CSV exported → {path}")


# ══════════════════════════════════════════════════════════════════════════════
# 12. ENTRY POINT: demo with invented texts
# ══════════════════════════════════════════════════════════════════════════════
# Running this file directly validates five invented documents (no real data).
# To run the validator on your own data, use run_validator.py.

if __name__ == "__main__":

    demo_texts = {
        1:  "O crime ocorreu na via pública, rua das Palmeiras, bairro Centro. "
            "Vítima atingida por disparo de arma de fogo. Laudo de necropsia "
            "indica como causa da morte traumatismo cranioencefálico. "
            "Havia testemunha ocular que presenciou o fato. "
            "Suspeito identificado e preso em flagrante. Autoria conhecida. "
            "Não houve intervenção policial no momento. Autor estava alcoolizado.",

        2:  "Vítima encontrada no interior da residência, Rua XV de Novembro. "
            "Instrumento: arma branca, golpes de faca. Aguarda resultado de necropsia. "
            "Não há testemunhas. Autor desconhecido. "
            "Policiais chegaram após o fato. Sem uso de drogas ou álcool.",

        3:  "Homicídio em zona rural, fazenda São João. "
            "Causa da morte: envenenamento por agrotóxico. "
            "Laudo de necropsia confirma intoxicação exógena. "
            "Testemunha declarou ter visto veículo suspeito. "
            "Autoria desconhecida. Sem intervenção policial. "
            "Toxicológico positivo para álcool e entorpecentes.",

        4:  "Crime no interior do bar Dois Irmãos, estabelecimento comercial. "
            "Vítima baleada com projétil de arma de fogo calibre 38. "
            "Causa mortis: ferimento por projétil de arma de fogo. "
            "Várias testemunhas presentes no local. "
            "Suspeito indicado como suspeito por testemunha. "
            "Morte em confronto com a polícia — auto de resistência. "
            "Suspeito estava drogado, sob efeito de entorpecentes.",

        5:  "Corpo encontrado às margens da rodovia BR-101. "
            "Instrumento não identificado. Causa da morte não determinada; aguarda laudo. "
            "Nenhuma pessoa presenciou o ocorrido. "
            "Não foi possível identificar o suspeito. Autoria não esclarecida. "
            "Sem sinais de uso de drogas ou álcool.",
    }

    text_df = pd.DataFrame({
        "NumMP": list(demo_texts.keys()),
        "Text":  [f"Original text doc {k}" for k in demo_texts],
        "TextP": list(demo_texts.values()),
    })

    nan = np.nan
    df_gpt = pd.DataFrame({
        "NumMP": [1,2,3,4,5],
        "local_tipo":             ["via_publica","residencia","zona_rural","estabelecimento_comercial","via_publica"],
        "instrumento_crime":      ["arma_fogo","arma_branca","veneno","arma_fogo",nan],
        "causa_mortis_indicada":  ["sim","nao","sim","sim","nao"],
        "suspeito_identificado":  ["sim","nao","nao","nao","nao"],
        "autoria_conhecida":      ["sim","nao","nao","nao","nao"],
        "existencia_testemunhas": ["sim","nao","sim","sim","nao"],
        "intervencao_policial":   ["sim","nao","nao","sim","nao"],
        "uso_substancias":        ["alcool","nao","desconhecido","drogas","nao"],
    })

    df_gemini = pd.DataFrame({
        "NumMP": [1,2,3,4,5],
        "local_tipo":             ["via_publica","residencia","zona_rural","estabelecimento_comercial","desconhecido"],
        "instrumento_crime":      ["arma_fogo","arma_branca","veneno","arma_fogo","desconhecido"],
        "causa_mortis_indicada":  ["sim",nan,"sim","sim","nao"],
        "suspeito_identificado":  ["sim","nao","nao","sim","nao"],
        "autoria_conhecida":      ["sim","nao","nao","nao","nao"],
        "existencia_testemunhas": ["sim","nao","sim","sim","nao"],
        "intervencao_policial":   ["nao","nao","nao","sim","nao"],
        "uso_substancias":        ["alcool","nao","ambos","drogas","nao"],
    })

    df_claude1 = pd.DataFrame({
        "NumMP": [1,2,3,4,5],
        "local_tipo":             ["via_publica","residencia","zona_rural","estabelecimento_comercial","via_publica"],
        "instrumento_crime":      ["arma_fogo","arma_branca","veneno","arma_fogo",nan],
        "causa_mortis_indicada":  ["sim",nan,"sim","sim","nao"],
        "suspeito_identificado":  ["sim","nao","nao","sim","nao"],
        "autoria_conhecida":      ["sim","nao","nao","sim","nao"],
        "existencia_testemunhas": ["sim","nao","sim","sim","nao"],
        "intervencao_policial":   ["nao","nao","nao","sim","nao"],
        "uso_substancias":        ["alcool","nao","ambos","drogas","nao"],
    })

    df_claude2 = pd.DataFrame({
        "NumMP": [1,2,3,4,5],
        "local_tipo":             ["via_publica","residencia","zona_rural","estabelecimento_comercial","via_publica"],
        "instrumento_crime":      ["arma_fogo","arma_branca","veneno","arma_fogo",nan],
        "causa_mortis_indicada":  ["sim","nao","sim","sim","nao"],
        "suspeito_identificado":  ["sim","nao","nao","sim","nao"],
        "autoria_conhecida":      ["sim","nao","nao","sim","nao"],
        "existencia_testemunhas": ["sim","nao","sim","sim","nao"],
        "intervencao_policial":   ["nao","nao","nao","sim","nao"],
        "uso_substancias":        ["alcool","nao","ambos","drogas","nao"],
    })

    report = run_evidence_score(
        text_df  = text_df,
        dfs_llms = {
            "df_gpt":     df_gpt,
            "df_gemini":  df_gemini,
            "df_claude1": df_claude1,
            "df_claude2": df_claude2,
        },
        lexicon_path = PROJECT_ROOT.parent / "lexicon" / "lexicon_evidence_score.json",
    )
    report.summary()
