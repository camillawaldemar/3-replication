"""
Tests whether the differences between positions are statistically significant.

Compares the same questions at two positions: document 1 against 10, and 10 against 20.
Reads results/answers.csv and saves results/drops.csv. The p-value is from McNemar's
exact test, and the interval is a 95% confidence interval for the paired difference.
"""
import csv
from math import comb, sqrt
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"
POSITIONS = ["1", "5", "10", "15", "20"]

with open(RESULTS / "answers.csv", newline="", encoding="utf-8-sig") as f:
    answers = {(r["model"], r["position"], r["question_id"]): r for r in csv.DictReader(f)}
models = list(dict.fromkeys(sorted(model for model, _, _ in answers)))
question_ids = sorted({qid for _, _, qid in answers})


def correct(model, position, qid):
    return int(answers[model, position, qid]["correct"])


def compare(model, start, end, ids):
    gained = sum(correct(model, end, q) > correct(model, start, q) for q in ids)
    lost = sum(correct(model, end, q) < correct(model, start, q) for q in ids)
    n, changed = len(ids), gained + lost
    change = (gained - lost) / n
    margin = 1.96 * sqrt((changed / n - change ** 2) / n)
    tail = sum(comb(changed, i) for i in range(min(gained, lost) + 1)) / 2 ** changed
    return {"change_points": f"{100 * change:.1f}", "ci_low": f"{100 * (change - margin):.1f}",
            "ci_high": f"{100 * (change + margin):.1f}", "p_value": "<0.0001" if 2 * tail < 0.0001 else f"{min(1, 2 * tail):.4f}"}


rows = []
for model in models:
    groups = {
        "all": question_ids,
        "not answered without documents":
            [q for q in question_ids if not correct(model, "no documents", q)],
        "no cut-off answers":
            [q for q in question_ids if all(
                answers[model, p, q]["stop_reason"] not in ("length", "max_tokens") for p in POSITIONS)],
    }
    for group, ids in groups.items():
        for start, end in (("1", "10"), ("10", "20")):
            rows.append({"model": model, "questions": group, "n": len(ids),
                         "from_position": start, "to_position": end, **compare(model, start, end, ids)})

with open(RESULTS / "drops.csv", "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
for r in rows:
    print(f"{r['model']:<24}{r['questions']:<31}{r['n']:>4}  {r['from_position']:>2} to {r['to_position']:<3}"
          f"{r['change_points']:>6}  [{r['ci_low']}, {r['ci_high']}]  p: {r['p_value']}")
