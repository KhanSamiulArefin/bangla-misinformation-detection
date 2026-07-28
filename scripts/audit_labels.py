"""
Manual audit tool: shows you a random sample of labeled posts one at a time,
you judge whether the auto-assigned labels are correct, and it saves your
verdicts to a CSV + prints an accuracy summary at the end.

USAGE:
    python audit_labels.py --in data/labeled.jsonl --n 40 --out data/audit_results.csv

For each entry it shows the title, text snippet, and auto-assigned labels,
opens nothing automatically (you copy the URL into your browser yourself to
check), then asks:
    - Is verdict correct? (y/n)
    - Is manipulation_type correct? (y/n)
    - If no to manipulation_type, what should it be? (free text, optional)

Press Ctrl+C at any time to stop early -- partial results are still saved.
"""

import argparse
import csv
import json
import random


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="in_path", default="data/labeled.jsonl")
    parser.add_argument("--n", type=int, default=40)
    parser.add_argument("--out", default="data/audit_results.csv")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible sampling")
    args = parser.parse_args()

    posts = []
    with open(args.in_path, encoding="utf-8") as f:
        for line in f:
            posts.append(json.loads(line))

    random.seed(args.seed)
    sample = random.sample(posts, min(args.n, len(posts)))

    results = []
    print(f"Auditing {len(sample)} entries. Press Ctrl+C to stop early (progress is saved).\n")

    try:
        for i, post in enumerate(sample, 1):
            print(f"\n{'='*70}")
            print(f"[{i}/{len(sample)}]  {post.get('title')}")
            print(f"URL: {post.get('url')}")
            print(f"Auto verdict: {post.get('verdict')}")
            print(f"Auto manipulation_type: {post.get('manipulation_type')}")
            text = post.get("raw_text") or ""
            print(f"\nSnippet: {text[:250]}")

            verdict_ok = input("\nIs the VERDICT correct? (y/n/skip): ").strip().lower()
            manip_ok = input("Is the MANIPULATION_TYPE correct? (y/n/skip): ").strip().lower()
            correct_manip = ""
            if manip_ok == "n":
                correct_manip = input("What should it be? (leave blank if unsure): ").strip()

            results.append({
                "post_id": post.get("post_id") or post.get("url"),
                "url": post.get("url"),
                "auto_verdict": post.get("verdict"),
                "verdict_correct": verdict_ok,
                "auto_manipulation_type": post.get("manipulation_type"),
                "manipulation_type_correct": manip_ok,
                "suggested_manipulation_type": correct_manip,
            })
    except KeyboardInterrupt:
        print("\n\nStopped early -- saving progress so far.")

    if not results:
        print("No results to save.")
        return

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    # Accuracy summary (excluding "skip" responses)
    verdict_judged = [r for r in results if r["verdict_correct"] in ("y", "n")]
    manip_judged = [r for r in results if r["manipulation_type_correct"] in ("y", "n")]

    verdict_acc = sum(1 for r in verdict_judged if r["verdict_correct"] == "y") / len(verdict_judged) if verdict_judged else 0
    manip_acc = sum(1 for r in manip_judged if r["manipulation_type_correct"] == "y") / len(manip_judged) if manip_judged else 0

    print(f"\n{'='*70}")
    print(f"Saved {len(results)} audited entries -> {args.out}")
    print(f"\nVerdict accuracy: {verdict_acc:.1%} ({len(verdict_judged)} judged)")
    print(f"Manipulation_type accuracy: {manip_acc:.1%} ({len(manip_judged)} judged)")
    print("\nUse these numbers in your methodology write-up.")


if __name__ == "__main__":
    main()