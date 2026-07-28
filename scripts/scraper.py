"""
Rumor Scanner (rumorscanner.com) fact-check scraper
----------------------------------------------------
Builds a dataset of (image, viral_caption, true_context, verdict) entries
for the out-of-context / misinformation detection project.

USAGE:
    pip install requests beautifulsoup4 tqdm --break-system-packages
    python scraper.py --category fact-check/politics --max-pages 20 --out data/politics.jsonl

NOTES:
- This site is WordPress-based. Try the REST API first (much cleaner than HTML
  scraping): https://rumorscanner.com/wp-json/wp/v2/posts
  If that's blocked/rate-limited, fall back to the HTML crawler below.
- Be a good citizen: this script rate-limits to 1 request/second and identifies
  itself with a descriptive User-Agent. Respect robots.txt.
- Always keep source_url in your final dataset for provenance / citation.
"""

import argparse
import json
import time
import re
from pathlib import Path

import requests
from bs4 import BeautifulSoup
from tqdm import tqdm

BASE_URL = "https://rumorscanner.com"
HEADERS = {
    "User-Agent": "Research-Bot/1.0 (academic misinformation dataset project; contact: YOUR_EMAIL_HERE)"
}
RATE_LIMIT_SECONDS = 1.0


def try_wp_rest_api(per_page=20, max_pages=5):
    """
    Attempt to use WordPress's built-in REST API. This is the preferred path:
    it returns clean JSON (title, content HTML, date, link, featured image)
    without needing to parse rendered HTML at all.
    """
    all_posts = []
    for page in range(1, max_pages + 1):
        url = f"{BASE_URL}/wp-json/wp/v2/posts"
        params = {"per_page": per_page, "page": page, "_embed": 1}
        resp = requests.get(url, headers=HEADERS, params=params, timeout=15)
        if resp.status_code != 200:
            print(f"REST API returned {resp.status_code} on page {page}, stopping.")
            break
        posts = resp.json()
        if not posts:
            break
        all_posts.extend(posts)
        time.sleep(RATE_LIMIT_SECONDS)
    return all_posts


def parse_wp_post(post):
    """Extract the fields we care about from a WP REST API post object."""
    title = BeautifulSoup(post.get("title", {}).get("rendered", ""), "html.parser").get_text(strip=True)
    content_html = post.get("content", {}).get("rendered", "")
    content_soup = BeautifulSoup(content_html, "html.parser")
    content_text = content_soup.get_text(separator="\n", strip=True)

    # Featured image, if embedded
    image_url = None
    embedded = post.get("_embedded", {})
    media = embedded.get("wp:featuredmedia", [])
    if media and isinstance(media, list):
        image_url = media[0].get("source_url")

    # Category slugs, if embedded
    categories = []
    terms = embedded.get("wp:term", [])
    for group in terms:
        for term in group:
            if term.get("taxonomy") == "category":
                categories.append(term.get("slug"))

    return {
        "post_id": post.get("id"),
        "title": title,
        "url": post.get("link"),
        "date": post.get("date"),
        "categories": categories,
        "raw_text": content_text,
        "image_url": image_url,
    }


def crawl_category_html(category_path, max_pages=10):
    """
    Fallback: crawl a category listing page by page and collect article URLs,
    then visit each article page directly. Use this if the REST API is
    disabled or rate-limited.

    category_path example: "category/fact-check/politics"
    """
    article_urls = set()
    for page in range(1, max_pages + 1):
        page_url = f"{BASE_URL}/{category_path}" if page == 1 else f"{BASE_URL}/{category_path}/page/{page}"
        resp = requests.get(page_url, headers=HEADERS, timeout=15)
        if resp.status_code != 200:
            print(f"Stopping at page {page}: HTTP {resp.status_code}")
            break
        soup = BeautifulSoup(resp.text, "html.parser")
        # Article links on this site follow /fact-check/{slug}/{id} or
        # /fact-story/{slug}/{id} etc. Adjust the regex if you target other categories.
        links = soup.find_all("a", href=re.compile(r"/(fact-check|fact-story|quick-fact|fact-file)/[^/]+/\d+$"))
        before = len(article_urls)
        for a in links:
            article_urls.add(a["href"])
        if len(article_urls) == before:
            # No new links found -> likely reached the end
            break
        time.sleep(RATE_LIMIT_SECONDS)
    return list(article_urls)


def parse_article_html(url):
    """Fetch and parse a single fact-check article page."""
    resp = requests.get(url, headers=HEADERS, timeout=15)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")

    title_tag = soup.find("h1")
    title = title_tag.get_text(strip=True) if title_tag else None

    # The main article body -- inspect the page's actual class names and
    # adjust this selector (WordPress themes vary). Common candidates:
    # article, .entry-content, .post-content
    body = soup.find("article") or soup.find(class_=re.compile("entry-content|post-content"))
    body_text = body.get_text(separator="\n", strip=True) if body else None

    # First content image (often the viral image being fact-checked)
    img_tag = body.find("img") if body else None
    image_url = img_tag["src"] if img_tag and img_tag.has_attr("src") else None

    return {
        "url": url,
        "title": title,
        "raw_text": body_text,
        "image_url": image_url,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["api", "html"], default="api")
    parser.add_argument("--category", default="category/fact-check/politics",
                         help="For html mode: category path, e.g. category/fact-check/politics")
    parser.add_argument("--max-pages", type=int, default=10)
    parser.add_argument("--out", default="data/output.jsonl")
    args = parser.parse_args()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    results = []
    if args.mode == "api":
        posts = try_wp_rest_api(max_pages=args.max_pages)
        for post in tqdm(posts, desc="Parsing posts"):
            results.append(parse_wp_post(post))
    else:
        urls = crawl_category_html(args.category, max_pages=args.max_pages)
        for url in tqdm(urls, desc="Fetching articles"):
            try:
                results.append(parse_article_html(url))
            except Exception as e:
                print(f"Failed on {url}: {e}")
            time.sleep(RATE_LIMIT_SECONDS)

    with open(args.out, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Saved {len(results)} entries to {args.out}")


if __name__ == "__main__":
    main()
