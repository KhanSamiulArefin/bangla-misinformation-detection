import csv

with open("data/audit_results.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

misses = [r for r in rows if r["manipulation_type_correct"] == "n"]
for r in misses:
    print(f"URL: {r['url']}")
    print(f"  Auto: {r['auto_manipulation_type']}  ->  Should be: {r['suggested_manipulation_type']}")