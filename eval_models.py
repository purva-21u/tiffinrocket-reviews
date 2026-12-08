import math, re, time
from collections import Counter, defaultdict
from reviews import load_reviews

rows = [r for r in load_reviews() if r["theme"] and r["sentiment"]]
split = int(len(rows) * 0.8)
tr, te = rows[:split], rows[split:]

def tok(s):
    return re.findall(r"[a-z0-9]+", s.lower())

RULES = [
    ("late_delivery", ["late", "delay", "slow", "90 min", "mins", "minute", "der"]),
    ("cold_food", ["cold", "thanda", "ice cold", "not even warm", "lukewarm"]),
    ("wrong_item", ["wrong", "missing", "no onion", "no spoon", "instead", "bheja", "galat"]),
    ("rude_staff", ["rude", "shouted", "impatient", "behaviour", "behavior", "badtameez", "agent"]),
    ("price", ["price", "expensive", "costly", "overpriced", "rs", "rupees", "tiny", "portion", "portiooon", "refund"]),
    ("app_issue", ["app", "crash", "crashed", "payment", "otp", "glitch", "login", "uninstalling"]),
]
NEG = {"late","delay","cold","thanda","wrong","missing","rude","shouted","worst","bekaar","bad","terrible","uninstalling","refund","crash","crashed"}
POS = {"love","loved","great","awesome","nice","good","accha","maza","best","recommended","yummy"}

def rule_pred(text):
    tl = text.lower()
    th, best_i = "other", 999999
    for k, kws in RULES:
        for kw in kws:
            idx = tl.find(kw)
            if idx != -1 and idx < best_i:
                best_i, th = idx, k
    ns = sum(1 for w in NEG if w in tl)
    ps = sum(1 for w in POS if w in tl)
    sent = "negative" if ns > ps else ("positive" if ps > ns else "neutral")
    return th, sent

def fit_nb(data, key):
    c_doc, c_tok, vocab = Counter(), defaultdict(Counter), set()
    for r in data:
        lbl = r[key]
        c_doc[lbl] += 1
        for w in tok(r["text"]):
            c_tok[lbl][w] += 1
            vocab.add(w)
    return c_doc, c_tok, len(vocab)

def pred_nb(model, text):
    c_doc, c_tok, vlen = model
    tot = sum(c_doc.values())
    ws = tok(text)
    best_score, best_lbl = None, "other"
    for c, cnt in c_doc.items():
        denom = sum(c_tok[c].values()) + vlen
        score = math.log(cnt / tot) + sum(math.log((c_tok[c][w] + 1) / denom) for w in ws)
        if best_score is None or score > best_score:
            best_score, best_lbl = score, c
    return best_lbl

m_th, m_se = fit_nb(tr, "theme"), fit_nb(tr, "sentiment")
t0 = time.perf_counter()
r_p = [rule_pred(r["text"]) for r in te]
dt_r = time.perf_counter() - t0
t0 = time.perf_counter()
nb_p = [(pred_nb(m_th, r["text"]), pred_nb(m_se, r["text"])) for r in te]
dt_nb = time.perf_counter() - t0

print(f"Total labelled: {len(rows)} | Val: {len(te)}")
print(f"Rule -> Theme acc: {sum(a == r['theme'] for (a, _), r in zip(r_p, te)) / len(te):.3f} | Sent acc: {sum(b == r['sentiment'] for (_, b), r in zip(r_p, te)) / len(te):.3f} | ~ms/1000: {dt_r / len(te) * 1000000:.1f}")
print(f"NB   -> Theme acc: {sum(a == r['theme'] for (a, _), r in zip(nb_p, te)) / len(te):.3f} | Sent acc: {sum(b == r['sentiment'] for (_, b), r in zip(nb_p, te)) / len(te):.3f} | ~ms/1000: {dt_nb / len(te) * 1000000:.1f}")
