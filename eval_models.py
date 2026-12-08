"""Compare keyword rules, Naive Bayes and the submitted hybrid with 5-fold cross-validation.

    python eval_models.py

Same numbers as RESEARCH.md. Needs data/reviews.csv (python data/generate.py --me <email>).
"""
import random
import time

import reviews.classifier as C

RULES = [
    ("late_delivery", ["late", "delay", "slow", "90 min", "mins", "minute", "der"]),
    ("cold_food", ["cold", "thanda", "ice cold", "not even warm", "lukewarm"]),
    ("wrong_item", ["wrong", "missing", "no onion", "no spoon", "instead", "bheja", "galat"]),
    ("rude_staff", ["rude", "shouted", "impatient", "behaviour", "behavior", "badtameez", "agent"]),
    ("price", ["price", "expensive", "costly", "overpriced", "rs", "rupees", "tiny", "portion", "portiooon", "refund"]),
    ("app_issue", ["app", "crash", "crashed", "payment", "otp", "glitch", "login", "uninstalling"]),
]
NEG = {"late", "delay", "cold", "thanda", "wrong", "missing", "rude", "shouted", "worst", "bekaar", "bad",
       "terrible", "uninstalling", "refund", "crash", "crashed"}
POS = {"love", "loved", "great", "awesome", "nice", "good", "accha", "maza", "best", "recommended", "yummy"}
K = 5


def rules_predict(text: str) -> dict:
    low = text.lower()
    theme, best = "other", 10**9
    for name, words in RULES:
        for w in words:
            i = low.find(w)
            if i != -1 and i < best:
                best, theme = i, name
    neg, pos = sum(w in low for w in NEG), sum(w in low for w in POS)
    return {"theme": theme, "sentiment": "negative" if neg > pos else "positive" if pos > neg else "neutral"}


def evaluate(make_predictor, rows):
    """5-fold CV: each review is predicted by a model that never saw it."""
    ok_theme = ok_sent = 0
    spent = 0.0
    for k in range(K):
        test = rows[k::K]
        train = [r for i, r in enumerate(rows) if i % K != k]
        predict = make_predictor(train)
        t0 = time.perf_counter()
        for r in test:
            p = predict(r["text"])
            ok_theme += p["theme"] == r["theme"]
            ok_sent += p["sentiment"] == r["sentiment"]
        spent += time.perf_counter() - t0
    n = len(rows)
    return ok_theme / n, ok_sent / n, spent / n * 1_000_000   # ms per 1,000 reviews


def make_nb(train):
    theme_m, sent_m = C._train_naive_bayes(train, "theme"), C._train_naive_bayes(train, "sentiment")
    return lambda text: {"theme": C._predict_nb(theme_m, text, "other"),
                         "sentiment": C._predict_nb(sent_m, text, "neutral")}


def make_hybrid(train):
    original = C.load_reviews
    C.load_reviews = lambda *a, **k: train        # the hybrid trains on this fold only
    try:
        return C._HybridClassifier().predict_one
    finally:
        C.load_reviews = original


def main() -> None:
    rows = [r for r in C.load_reviews() if r["theme"] and r["sentiment"]]
    random.seed(0)
    random.shuffle(rows)
    print(f"{len(rows)} labelled reviews, {K}-fold cross-validation")
    for name, maker in [("Keyword rules", lambda train: rules_predict), ("Naive Bayes", make_nb),
                        ("Hybrid", make_hybrid)]:
        theme, sent, ms = evaluate(maker, rows)
        print(f"{name:<14} theme {theme:.3f} | sentiment {sent:.3f} | ~{ms:.0f} ms per 1,000 reviews")


if __name__ == "__main__":
    main()
