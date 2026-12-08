# RESEARCH.md: Level 2, Customer Complaints

## 1. Question

Which method should tag TiffinRocket reviews with a **theme** (7 classes) and a **sentiment** (3 classes)?
I compared three methods on the 600 labelled reviews in my own `data/reviews.csv`.

## 2. Methods compared

| # | Method | How it works |
| - | ------ | ------------ |
| 1 | **Keyword rules** | Word lists per theme. The theme is the keyword that appears earliest in the text (so the first complaint wins). Sentiment compares counts of negative and positive words. |
| 2 | **Naive Bayes (NB)** | Multinomial NB on unigram word counts, Laplace smoothing, one model for theme and one for sentiment. Written from scratch, no libraries. |
| 3 | **Hybrid (submitted)** | NB plus rules: the earliest keyword decides the theme when it appears in the first 60 characters, repeated letters are collapsed ("portiooon" to "portioon"), and sarcasm and neutral cue patterns override the sentiment. |

I did not try an AI model (`llm.py`). It needs a model server and would cost time per review, and the data is small and repetitive.

## 3. How I measured

- **5-fold cross-validation** on the 600 labelled reviews, shuffled with a fixed seed (`random.seed(0)`).
  Each review is predicted by a model that never saw it. Every method uses the same folds.
- An earlier single 80/20 split (the first 480 rows train, the last 120 test) is not used for the final numbers.
  The file is ordered by date, so that test set is only the last days, and 120 rows is too few to trust.
- **Cost per 1,000 reviews**: prediction time on my laptop (CPU, Python 3.10) and money.
  All three run locally, so the money cost is **₹0**.

## 4. Results

| Method | Theme accuracy | Sentiment accuracy | Predict time per 1,000 reviews | Money per 1,000 |
| ------ | -------------- | ------------------ | ------------------------------ | --------------- |
| Keyword rules | 0.533 | 0.500 | ~23 ms | ₹0 |
| Naive Bayes | **0.802** | **0.860** | ~83 ms | ₹0 |
| Hybrid (submitted) | 0.795 | 0.810 | ~354 ms | ₹0 |

Training takes about 5 ms (it runs when the package is first used). Differences of about 1 point are within noise at this
sample size (600 reviews), so I treat NB and the Hybrid as equal on theme.

## 5. What I found

- **Rules alone are not enough** (about 0.5). One keyword is not enough: "app" appears in praise,
  "rider" appears in late-delivery complaints, and Hinglish and typos slip through.
- **NB is a strong baseline.** The reviews come from a limited set of phrasings, so word counts separate the themes well.
- **Rules did not beat NB.** The Hybrid is the same on theme and about 5 points worse on sentiment. The cue lists sometimes override a correct NB answer.
- **Main errors** (Hybrid, cross-validation):
  - `other` read as `app_issue` or `rude_staff`, for example "found a hair in my food. uninstalling!!!", because "uninstalling", "app" and "rider" fire on non-problems.
  - Praise with a small caveat, such as "love it, only the raita was missing, no problem", read as `wrong_item`.
  - `late_delivery` read as `rude_staff`, because "rider" appears early in the text.
- **Noisy labels.** The README says the labels were made by a busy intern, so some "errors" may be label mistakes. Real accuracy is hard to push far above 0.85.

## 6. Choice

I submit the **Hybrid**. I can't claim it is more accurate than NB, because it isn't in my numbers. I kept it for
behaviour the labelled data can't show: the README rules about sarcasm ("great, only 90 minutes late" is negative) and about
choosing the first complaint, with tests for both in `tests/test_edge_cases.py`. The cost is a loss of about 5 points
of sentiment accuracy against plain NB. With more time I would remove the cues that override NB wrongly, and then re-run this table.

## 7. Unlabelled data

The 868 unlabelled reviews were **not used**. I trained only on the 600 labelled reviews and invented no labels.
A next step would be self-training: label the unlabelled reviews with the model, keep only the confident ones, and retrain.

## 8. Limits

- 600 labelled reviews, one dataset, one seed. The numbers will move a little on other data.
- Cross-validation on data the rules were tuned by looking at is slightly optimistic for the rules and the Hybrid.
- Sarcasm is only handled by a few fixed phrases, and I did not measure it separately because the labels don't mark sarcasm.
