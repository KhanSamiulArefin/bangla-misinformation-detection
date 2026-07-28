"""
Step 2: Turn raw scraped posts into a structured dataset.

Reads data/all_posts.jsonl (from scraper.py) and produces a new file where
each entry has:
    - verdict: "false" | "misleading" | "true" | "unknown"
    - manipulation_type: "old_media_reused" | "ai_generated_edited" |
                          "fabricated_quote" | "unrelated_event" | "other"
    - viral_caption_guess: best-effort short snippet of the claim
    - everything from the original post (title, url, image_url, raw_text)

This is a RULE-BASED first pass using Bangla keyword matching. It will not
be perfect -- treat it as a fast way to get a labeled draft, then manually
review and correct a sample (see the "manual review" section at the bottom)
before trusting it for anything you'll cite in a report.

USAGE:
    python label_posts.py --in data/all_posts.jsonl --out data/labeled.jsonl
"""

import argparse
import json
import re

# --- Keyword rules -----------------------------------------------------
# Order matters: more specific patterns should be checked before general ones.

VERDICT_RULES = [
    ("false", ["ভুয়া", "মিথ্যা", "ভুল", "সত্য নয়", "সঠিক নয়"]),
    ("misleading", ["বিভ্রান্তিকর", "অর্ধসত্য"]),
    ("true", ["সত্য", "সঠিক"]),
]

# Updated MANIPULATION_RULES snippet for label_posts.py
MANIPULATION_RULES = [
    ("ai_generated_edited", ["এআই", "কৃত্রিম বুদ্ধিমত্তা", "এআই দিয়ে তৈরি", "এআই সম্পাদিত", "সম্পাদিত", "ডিজিটাল প্রযুক্তির"]),
    ("fabricated_photocard", ["সম্পাদিত ফটোকার্ড", "ফটোকার্ড প্রচার", "নামে সম্পাদিত", "ভুয়া ফটোকার্ড"]),
    ("old_media_reused", ["পুরোনো ভিডিও", "পুরোনো ছবি", "পুরনো ভিডিও", "পুরনো ছবি"]),
    ("fabricated_quote", ["নামে ভুয়া মন্তব্য", "বক্তব্য প্রচার", "মন্তব্য করেননি"]),
    ("fabricated_incident", ["সত্য নয়", "সঠিক নয়", "এমন কোনো ঘটনা ঘটেনি", "কোনো তথ্য পাওয়া যায়নি"]),
    ("false_context", ["প্রকৃতপক্ষে", "প্রকৃত ঘটনা", "প্রকৃত কারণ", "মূলত", "আসল ঘটনা"])
]

MANIPULATION_REGEX_RULES = [
    ("old_media_reused", re.compile(r"\d{4}\s*সালের\s*(ভিডিও|ছবি)")),
]


def detect_label(text, rules, default="unknown"):
    if not text:
        return default
    for label, keywords in rules:
        for kw in keywords:
            if kw in text:
                return label
    for label, pattern in MANIPULATION_REGEX_RULES:
        if pattern.search(text):
            return label
    return default


def guess_caption(text, title):
    """
    Best-effort: many articles state the claim near the start, often after
    'দাবি:' (Claim:) or similar. Fall back to the title if no explicit
    claim marker is found.
    """
    if not text:
        return title

    match = re.search(r"দাবি[:：]?\s*(.+?)(?:\n|।)", text)
    if match:
        return match.group(1).strip()

    # fall back: first ~200 chars of body text
    return text[:200].strip()


def process(in_path, out_path):
    total = 0
    counts = {"verdict": {}, "manipulation_type": {}}

    with open(in_path, encoding="utf-8") as fin, open(out_path, "w", encoding="utf-8") as fout:
        for line in fin:
            post = json.loads(line)
            text = post.get("raw_text") or ""
            title = post.get("title") or ""

            combined = f"{title}\n{text}"
            verdict = detect_label(combined, VERDICT_RULES)
            manipulation_type = detect_label(combined, MANIPULATION_RULES, default="other")
            caption_guess = guess_caption(text, title)

            post["verdict"] = verdict
            post["manipulation_type"] = manipulation_type
            post["viral_caption_guess"] = caption_guess

            fout.write(json.dumps(post, ensure_ascii=False) + "\n")

            total += 1
            counts["verdict"][verdict] = counts["verdict"].get(verdict, 0) + 1
            counts["manipulation_type"][manipulation_type] = counts["manipulation_type"].get(manipulation_type, 0) + 1

    print(f"Processed {total} posts -> {out_path}\n")
    print("Verdict distribution:")
    for k, v in sorted(counts["verdict"].items(), key=lambda x: -x[1]):
        print(f"  {k}: {v}")
    print("\nManipulation type distribution:")
    for k, v in sorted(counts["manipulation_type"].items(), key=lambda x: -x[1]):
        print(f"  {k}: {v}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="in_path", default="data/all_posts.jsonl")
    parser.add_argument("--out", dest="out_path", default="data/labeled.jsonl")
    args = parser.parse_args()
    process(args.in_path, args.out_path)