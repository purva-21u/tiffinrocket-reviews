"""Print the weekly report (top 3 problems) for every week in data/reviews.csv.

    python print_weekly_reports.py
"""
from datetime import date, timedelta

from reviews import load_reviews, weekly_report


def main() -> None:
    rows = load_reviews()
    # Use only date and text, so every review is tagged by our classifier.
    reviews = [{"date": r["date"], "text": r["text"]} for r in rows]
    first = date.fromisoformat(min(r["date"] for r in reviews))
    last = date.fromisoformat(max(r["date"] for r in reviews))

    week_start = first
    while week_start <= last:
        week_end = week_start + timedelta(days=6)
        print(f"\nWeek {week_start} to {week_end}")
        report = weekly_report(reviews, week_start.isoformat())
        if not report:
            print("  no complaints")
        for i, item in enumerate(report, 1):
            print(f"  {i}. {item['theme']:<14} {item['count']:>3} reviews | e.g. \"{item['example']}\"")
        week_start += timedelta(days=7)


if __name__ == "__main__":
    main()
