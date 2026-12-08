from reviews import classify, weekly_report


def test_hinglish_and_typos():
    out = classify([
        "khana bilkul thanda tha",
        "galat order bheja",
        "tiny portiooon for 350 rs",
        "app crashed during otp login",
    ])
    assert [x["theme"] for x in out] == ["cold_food", "wrong_item", "price", "app_issue"]
    assert all(x["sentiment"] == "negative" for x in out)


def test_sarcasm_neutral_and_other():
    out = classify([
        "great, only 90 minutes late",
        "it was ok, chalega",
        "biryani taste was awesome, loved it",
    ])
    assert out[0] == {"theme": "late_delivery", "sentiment": "negative"}
    assert out[1]["sentiment"] == "neutral"
    assert out[2] == {"theme": "other", "sentiment": "positive"}


def test_multi_issue_first_problem():
    out = classify([
        "delivery was 60 mins late and food was also cold",
        "food arrived ice cold and rider was rude too",
    ])
    assert out[0]["theme"] == "late_delivery"
    assert out[1]["theme"] == "cold_food"


def test_weekly_report_window_ties_and_example():
    reviews = [
        {"date": "2026-10-04", "text": "before window", "theme": "late_delivery", "sentiment": "negative"},
        {"date": "2026-10-06", "text": "cold soup second", "theme": "cold_food", "sentiment": "negative"},
        {"date": "2026-10-05", "text": "cold biryani first", "theme": "cold_food", "sentiment": "negative"},
        {"date": "2026-10-05", "text": "app crash A", "theme": "app_issue", "sentiment": "negative"},
        {"date": "2026-10-05", "text": "app crash B", "theme": "app_issue", "sentiment": "negative"},
        {"date": "2026-10-07", "text": "taste was weird", "theme": "other", "sentiment": "negative"},
        {"date": "2026-10-08", "text": "loved the food", "theme": "cold_food", "sentiment": "positive"},
        {"date": "2026-10-12", "text": "after window", "theme": "late_delivery", "sentiment": "negative"},
    ]
    rep = weekly_report(reviews, "2026-10-05")
    assert rep == [
        {"theme": "app_issue", "count": 2, "example": "app crash A"},
        {"theme": "cold_food", "count": 2, "example": "cold biryani first"},
    ]