# Rumor Scanner Dataset Builder — Starter Kit

## What this does
Collects fact-check articles from rumorscanner.com so you can build a
(image, viral_caption, true_context, verdict) dataset for out-of-context
misinformation detection in Bangla.

## Setup
```bash
pip install requests beautifulsoup4 tqdm --break-system-packages
```

## Step 1: Try the REST API first (recommended)
```bash
python scraper.py --mode api --max-pages 20 --out data/raw_posts.jsonl
```
This is the cleanest path if rumorscanner.com's WordPress REST API is open.
It gives you structured JSON directly — no HTML parsing needed.

## Step 2: Fallback to HTML crawling if the API is blocked/limited
```bash
python scraper.py --mode html --category category/fact-check/politics --max-pages 10 --out data/politics.jsonl
```
Repeat for each category you want (national, sports, health, scam, etc. —
see the site's category list). You WILL need to inspect the actual rendered
HTML in your browser's dev tools and adjust the CSS selectors in
`parse_article_html()` — WordPress themes change over time, so the selector
names in this script are a starting guess, not guaranteed to match exactly.

## Step 3: Turn raw scraped text into structured labels
The raw `raw_text` field will contain the full Bangla fact-check narrative
(claim, evidence, verdict) mixed together. You now need to split this into:

- `viral_caption`: the false claim as it circulated (often quoted near the
  top of the article, sometimes in a "দাবি:" / "Claim:" block)
- `true_context`: what fact-checkers actually found
- `verdict`: false / misleading / true (site typically states this explicitly,
  e.g. "ভুয়া" = fake, "বিভ্রান্তিকর" = misleading)
- `manipulation_type`: categorize manually or with a rule-based classifier —
  look for keyword patterns like "পুরোনো ভিডিও" (old video), "এআই" (AI-generated/edited),
  "ভিন্ন ঘটনার" (different/unrelated event) to auto-tag categories, then
  spot-check a sample by hand.

A simple approach: write a second script that uses regex/keyword rules to
pull the claim and verdict out of `raw_text`, then manually review and
correct a sample (e.g. 100-200 entries) to check your extraction accuracy
before scaling up.

## Step 4: Balance the dataset
Pair your false/misleading entries with an equal number of TRUE, correctly
captioned images (e.g. from verified news photos, or Rumor Scanner's own
"ভুয়া নয়" verified-true reports if they publish those) so your classifier
learns the actual signal, not just "any Rumor Scanner article = fake."

## Ethics / attribution
- Keep `source_url` on every entry — you need it for citation and it's the
  right thing to do given this is someone else's verification labor.
- Rate limit requests (already set to 1/sec in this script) — don't hammer
  their server.
- Consider reaching out to Rumor Scanner directly about a research
  collaboration before publishing/sharing the scraped dataset widely.
"# bangla-misinformation-detection" 
