"""Theme and sentiment for TiffinRocket reviews, and the weekly report.

Write `classify` and `weekly_report` so they do exactly what their docstrings say. `load_reviews` is done for you.
Use any approach you like (rules, a trained model, an AI model through llm.py, or a mix): RESEARCH.md says why.
You may add files, modules and packages (list them in requirements.txt), but keep these two functions importable
as `from reviews import classify, weekly_report`.
"""
from __future__ import annotations

import csv
import math
import re
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path

THEMES = ("late_delivery", "cold_food", "wrong_item", "rude_staff", "price", "app_issue", "other")
SENTIMENTS = ("positive", "negative", "neutral")
DATA = Path(__file__).resolve().parents[1] / "data" / "reviews.csv"

_THEME_PATTERNS: list[tuple[str, list[str]]] = [
    (
        "late_delivery",
        [
            r"\blate\b", r"\bdelay\w*\b", r"\bslow\b", r"\bmins?\b", r"\bminutes?\b",
            r"\bhrs?\b", r"\bhours?\b", r"\bder\b", r"\bderi\b", r"\bwaited\b", r"\bwaiting\b",
        ],
    ),
    (
        "cold_food",
        [
            r"\bcold\b", r"\bice\s*cold\b", r"\bthanda\b", r"\bthandi\b",
            r"\bnot\s+even\s+warm\b", r"\blukewarm\b", r"\bunwarm\b",
        ],
    ),
    (
        "wrong_item",
        [
            r"\bwrong\b", r"\bmissing\b", r"\bno\s+onion\b", r"\bno\s+spoon\b", r"\bno\s+cutlery\b",
            r"\binstead\b", r"\bbheja\b", r"\bgalat\b", r"\bextra\b", r"\bforgot\b", r"\bforgotten\b",
        ],
    ),
    (
        "rude_staff",
        [
            r"\brude\b", r"\bshout\w*\b", r"\bimpatient\b", r"\bbehav\w*\b",
            r"\bbadtameez\w*\b", r"\bagent\b", r"\brider\b", r"\bdelivery\s+boy\b", r"\bstaff\b",
        ],
    ),
    (
        "price",
        [
            r"\bprice\w*\b", r"\bcost\w*\b", r"\bexpensive\b", r"\boverpriced\b",
            r"\brs\.?\b", r"\brupees?\b", r"\btiny\b", r"\bportion\w*\b", r"\brefund\w*\b", r"\bmehnga\b",
        ],
    ),
    (
        "app_issue",
        [
            r"\bapp\b", r"\bcrash\w*\b", r"\bpayment\w*\b", r"\botp\b", r"\bglitch\w*\b",
            r"\blogin\b", r"\bsign\s*in\b", r"\buninstall\w*\b", r"\bbug\w*\b", r"\bfail\w*\b",
        ],
    ),
]

_NEG_CUES = [
    r"\blate\b", r"\bdelay\w*\b", r"\bcold\b", r"\bthanda\b", r"\bthandi\b",
    r"\bwrong\b", r"\bmissing\b", r"\brude\b", r"\bshout\w*\b", r"\bimpatient\b",
    r"\bworst\b", r"\bbekaar\b", r"\bbad\b", r"\bterrible\b", r"\bawful\b",
    r"\buninstall\w*\b", r"\brefund\w*\b", r"\bcrash\w*\b", r"\bfail\w*\b",
    r"\boverpriced\b", r"\bexpensive\b", r"\bdisappointed\b", r"\bgalat\b", r"\bbadtameez\w*\b",
]
_POS_CUES = [
    r"\blove\w*\b", r"\bgreat\b", r"\bawesome\b", r"\bnice\b", r"\bgood\b",
    r"\baccha\b", r"\bachha\b", r"\bmaza\b", r"\bbest\b", r"\brecommend\w*\b", r"\byummy\b", r"\bfresh\b",
]
_NEUTRAL_CUES = [r"\bok\b", r"\bokay\b", r"\bchalega\b", r"\bsame\s+as\s+always\b", r"\baverage\b", r"\bso\s*so\b"]
_SARCASM_CUES = [r"\bgreat\s*,\s*only\b", r"\bonly\s+\d+\s*(min|mins|minutes|hr|hrs|hours)\b", r"\bjust\s+\d+\s*(min|mins|minutes)\s+late\b"]


def load_reviews(path: str | Path = DATA) -> list[dict]:
    """Every row of reviews.csv as a dict of strings: review_id, date, text, theme, sentiment
    (theme and sentiment are "" when the review is not labelled). Done for you."""
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _tokens(text: str) -> list[str]:
    cleaned = re.sub(r"(.)\1{2,}", r"\1\1", text.lower())
    return re.findall(r"[a-z0-9]+", cleaned)


def _train_naive_bayes(rows: list[dict], field: str):
    doc_counts: Counter[str] = Counter()
    tok_counts: dict[str, Counter[str]] = defaultdict(Counter)
    vocab: set[str] = set()
    for r in rows:
        label = r.get(field, "")
        if not label:
            continue
        doc_counts[label] += 1
        for tok in _tokens(r.get("text", "")):
            tok_counts[label][tok] += 1
            vocab.add(tok)
    return doc_counts, tok_counts, max(1, len(vocab))


def _predict_nb(model, text: str, fallback: str) -> str:
    doc_counts, tok_counts, vocab_size = model
    if not doc_counts:
        return fallback
    total_docs = sum(doc_counts.values())
    words = _tokens(text)
    best_label = fallback
    best_score = float("-inf")
    for label, count in doc_counts.items():
        denom = sum(tok_counts[label].values()) + vocab_size
        score = math.log(count / total_docs)
        for w in words:
            score += math.log((tok_counts[label][w] + 1) / denom)
        if score > best_score:
            best_score = score
            best_label = label
    return best_label


def _rule_theme(text: str) -> tuple[str | None, int]:
    lower = re.sub(r"(.)\1{2,}", r"\1\1", text.lower())
    earliest_pos: int | None = None
    earliest_theme: str | None = None
    for theme, patterns in _THEME_PATTERNS:
        for pat in patterns:
            m = re.search(pat, lower)
            if m and (earliest_pos is None or m.start() < earliest_pos):
                earliest_pos = m.start()
                earliest_theme = theme
    return earliest_theme, (earliest_pos if earliest_pos is not None else 10**9)


def _rule_sentiment(text: str) -> str | None:
    lower = re.sub(r"(.)\1{2,}", r"\1\1", text.lower())
    if any(re.search(p, lower) for p in _SARCASM_CUES):
        return "negative"
    neg_hits = sum(1 for p in _NEG_CUES if re.search(p, lower))
    pos_hits = sum(1 for p in _POS_CUES if re.search(p, lower))
    if neg_hits > pos_hits:
        return "negative"
    if pos_hits > neg_hits and not any(re.search(p, lower) for p in [r"\bbekaar\b", r"\bworst\b", r"\buninstall\w*\b"]):
        return "positive"
    if any(re.search(p, lower) for p in _NEUTRAL_CUES) and neg_hits == 0:
        return "neutral"
    return None


class _HybridClassifier:
    def __init__(self) -> None:
        labelled = [r for r in load_reviews() if r.get("theme") in THEMES and r.get("sentiment") in SENTIMENTS]
        self._theme_model = _train_naive_bayes(labelled, "theme")
        self._sent_model = _train_naive_bayes(labelled, "sentiment")

    def predict_one(self, text: str) -> dict[str, str]:
        safe_text = text or ""
        rule_th, rule_pos = _rule_theme(safe_text)
        nb_th = _predict_nb(self._theme_model, safe_text, "other")

        if rule_th is not None:
            # Explicit complaint keyword found; prefer earliest matched theme if strong, else model
            theme = rule_th if rule_pos <= 60 or nb_th == "other" else nb_th
        else:
            theme = nb_th if nb_th in THEMES else "other"

        rule_sent = _rule_sentiment(safe_text)
        nb_sent = _predict_nb(self._sent_model, safe_text, "neutral")
        sentiment = rule_sent if rule_sent is not None else (nb_sent if nb_sent in SENTIMENTS else "neutral")

        if theme == "other" and sentiment == "negative" and rule_sent is None:
            # Keep non-complaint praise/neutral as non-negative unless explicitly negative
            lower = safe_text.lower()
            if any(k in lower for k in ("accha", "achha", "good", "nice", "maza", "ok", "chalega")) and not any(
                k in lower for k in ("worst", "bekaar", "bad", "terrible", "late", "cold", "wrong", "rude", "crash")
            ):
                sentiment = "neutral"

        return {"theme": theme, "sentiment": sentiment}


_CLASSIFIER: _HybridClassifier | None = None


def _get_classifier() -> _HybridClassifier:
    global _CLASSIFIER
    if _CLASSIFIER is None:
        _CLASSIFIER = _HybridClassifier()
    return _CLASSIFIER


def classify(texts: list[str]) -> list[dict]:
    """One {"theme": str, "sentiment": str} per text, in the same order (an empty list gives []).

    theme is one of THEMES: the main problem the review is about. When a review mentions two problems, it is the
    one the customer complains about first and most. A review with no problem (praise, "it was ok", or a complaint
    that is none of the six, such as the taste) is "other".
    sentiment is one of SENTIMENTS: how the customer feels. Sarcasm counts as what they mean:
    "great, only 90 minutes late" is negative.

    We call it on a few hundred reviews you have never seen, written the same way as yours.
    """
    if not texts:
        return []
    clf = _get_classifier()
    return [clf.predict_one(t) for t in texts]


def weekly_report(reviews: list[dict], week_start: str) -> list[dict]:
    """The top 3 problems in one week, as [{"theme": str, "count": int, "example": str}, ...].

    reviews: dicts with at least "date" ("YYYY-MM-DD") and "text". If a review already has "theme" and "sentiment"
    (both non-empty), use them as they are; otherwise classify it.
    week_start: "YYYY-MM-DD"; the week is that day and the 6 days after it. Ignore reviews outside the week.

    Count only negative reviews, and never the theme "other". Return the 3 themes with the most such reviews,
    most first (a tie goes in alphabetical order of theme); fewer if fewer themes have any. count is the number of
    those reviews; example is the text of the earliest one (by date, then by its place in the list).
    """
    start_dt = date.fromisoformat(week_start)
    end_dt = start_dt + timedelta(days=6)

    in_week: list[tuple[int, str, dict]] = []
    missing_indices: list[int] = []

    for idx, rev in enumerate(reviews):
        rev_date_str = rev.get("date", "")
        if not rev_date_str:
            continue
        rev_dt = date.fromisoformat(rev_date_str)
        if start_dt <= rev_dt <= end_dt:
            in_week.append((idx, rev_date_str, rev))
            has_theme = bool(rev.get("theme"))
            has_sent = bool(rev.get("sentiment"))
            if not (has_theme and has_sent):
                missing_indices.append(len(in_week) - 1)

    if missing_indices:
        preds = classify([in_week[pos][2].get("text", "") for pos in missing_indices])
        for pos, pred in zip(missing_indices, preds):
            orig_idx, rev_date_str, rev = in_week[pos]
            merged = dict(rev)
            if not merged.get("theme"):
                merged["theme"] = pred["theme"]
            if not merged.get("sentiment"):
                merged["sentiment"] = pred["sentiment"]
            in_week[pos] = (orig_idx, rev_date_str, merged)

    grouped: dict[str, list[tuple[str, int, str]]] = defaultdict(list)
    for orig_idx, rev_date_str, rev in in_week:
        theme = rev.get("theme", "")
        sentiment = rev.get("sentiment", "")
        if sentiment == "negative" and theme in THEMES and theme != "other":
            grouped[theme].append((rev_date_str, orig_idx, rev.get("text", "")))

    ranked_themes = sorted(grouped.keys(), key=lambda t: (-len(grouped[t]), t))[:3]
    report: list[dict] = []
    for theme in ranked_themes:
        items = sorted(grouped[theme], key=lambda item: (item[0], item[1]))
        report.append({
            "theme": theme,
            "count": len(items),
            "example": items[0][2],
        })
    return report
