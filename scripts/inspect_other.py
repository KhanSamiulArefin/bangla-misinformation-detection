"""
Inspect a random sample of posts labeled manipulation_type == "other"
so you can spot common patterns and add new keyword rules.

USAGE:
    python inspect_other.py --in data/labeled.jsonl --n 15
"""

import argparse
import json
import random


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="in_path", default="data/labeled.jsonl")
    parser.add_argument("--n", type=int, default=15)
    parser.add_argument("--filter", default="other",
                         help="Which manipulation_type value to sample (default: other)")
    args = parser.parse_args()

    posts = []
    with open(args.in_path, encoding="utf-8") as f:
        for line in f:
            post = json.loads(line)
            if post.get("manipulation_type") == args.filter:
                posts.append(post)

    print(f"Found {len(posts)} posts with manipulation_type == '{args.filter}'\n")
    sample = random.sample(posts, min(args.n, len(posts)))

    for i, post in enumerate(sample, 1):
        print(f"--- {i} ---")
        print(f"Title: {post.get('title')}")
        print(f"URL: {post.get('url')}")
        text = post.get("raw_text") or ""
        print(f"Text snippet: {text[:300]}")
        print()


if __name__ == "__main__":
    main()
