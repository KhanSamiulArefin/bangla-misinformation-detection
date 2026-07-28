"""
Downloads the actual image files referenced by image_url in your labeled
dataset, saving them locally and adding a local_image_path field so your
CV/model code has real files to work with instead of just URLs.

USAGE:
    python download_images.py --in data/labeled_v2.jsonl --out data/labeled_with_images.jsonl --img-dir data/images

Expect some failures (broken links, deleted images, redirects) -- that's
normal, typically 10-15% loss. Failed downloads are logged to a separate
file so you can review them.
"""

import argparse
import json
import time
from pathlib import Path
from urllib.parse import urlparse

import requests

HEADERS = {
    "User-Agent": "Research-Bot/1.0 (academic misinformation dataset project; contact: YOUR_EMAIL_HERE)"
}
RATE_LIMIT_SECONDS = 0.5
TIMEOUT = 15


def guess_extension(url, content_type):
    # Try content-type first (most reliable)
    if content_type:
        if "jpeg" in content_type or "jpg" in content_type:
            return ".jpg"
        if "png" in content_type:
            return ".png"
        if "webp" in content_type:
            return ".webp"
    # Fall back to URL path extension
    path = urlparse(url).path
    ext = Path(path).suffix
    if ext and len(ext) <= 5:
        return ext
    return ".jpg"  # default guess


def download_one(url, dest_path):
    resp = requests.get(url, headers=HEADERS, timeout=TIMEOUT, stream=True)
    resp.raise_for_status()
    content_type = resp.headers.get("Content-Type", "")
    final_path = dest_path.with_suffix(guess_extension(url, content_type))
    with open(final_path, "wb") as f:
        for chunk in resp.iter_content(chunk_size=8192):
            f.write(chunk)
    return final_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="in_path", default="data/labeled_v2.jsonl")
    parser.add_argument("--out", dest="out_path", default="data/labeled_with_images.jsonl")
    parser.add_argument("--img-dir", default="data/images")
    parser.add_argument("--failures-out", default="data/download_failures.jsonl")
    args = parser.parse_args()

    img_dir = Path(args.img_dir)
    img_dir.mkdir(parents=True, exist_ok=True)

    posts = []
    with open(args.in_path, encoding="utf-8") as f:
        for line in f:
            posts.append(json.loads(line))

    success_count = 0
    fail_count = 0

    with open(args.out_path, "w", encoding="utf-8") as fout, \
         open(args.failures_out, "w", encoding="utf-8") as ffail:

        for i, post in enumerate(posts, 1):
            image_url = post.get("image_url")
            post_id = post.get("post_id") or i

            if not image_url:
                post["local_image_path"] = None
                fout.write(json.dumps(post, ensure_ascii=False) + "\n")
                fail_count += 1
                continue

            dest_stub = img_dir / f"{post_id}"
            try:
                final_path = download_one(image_url, dest_stub)
                post["local_image_path"] = str(final_path)
                success_count += 1
            except Exception as e:
                post["local_image_path"] = None
                ffail.write(json.dumps({"post_id": post_id, "image_url": image_url, "error": str(e)}, ensure_ascii=False) + "\n")
                fail_count += 1

            fout.write(json.dumps(post, ensure_ascii=False) + "\n")

            if i % 25 == 0:
                print(f"Progress: {i}/{len(posts)} ({success_count} ok, {fail_count} failed)")

            time.sleep(RATE_LIMIT_SECONDS)

    print(f"\nDone. {success_count} images downloaded, {fail_count} failed.")
    print(f"Dataset with local paths -> {args.out_path}")
    print(f"Failure log -> {args.failures_out}")


if __name__ == "__main__":
    main()