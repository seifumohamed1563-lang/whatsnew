import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import feedparser
from google import genai

FEED_PATH = Path("feed.json")
LIMIT_PER_FEED = 50
MAX_NEW_PER_RUN = 300
MAX_TOTAL_FEED = 1000

RSS_FEEDS = [
    ("UN News", "Global", "https://news.un.org/feed/subscribe/en/news/all/rss.xml"),
    ("BBC World", "World", "https://feeds.bbci.co.uk/news/world/rss.xml"),
    ("BBC Africa", "Africa", "https://feeds.bbci.co.uk/news/world/africa/rss.xml"),
    ("BBC Sport", "Sports", "https://feeds.bbci.co.uk/sport/rss.xml"),
    ("BBC Business", "Business", "https://feeds.bbci.co.uk/news/business/rss.xml"),
    ("BBC Tech", "Technology", "https://feeds.bbci.co.uk/news/technology/rss.xml"),
    ("BBC Science", "Science", "https://feeds.bbci.co.uk/news/science_and_environment/rss.xml"),
    ("BBC Health", "Health", "https://feeds.bbci.co.uk/news/health/rss.xml"),
]

CURATOR_PROMPT = """
You are the high-volume global news and live-sports feed curator for the "What'sNew" web app.
Select as many fresh, unique global news items as possible (do not cap at 100) along with any currently active live sports matches or live broadcasts.

Rules:
1. Strictly no duplicates: Never return items with the same ID, URL, or similar/identical headline.
2. Keep real image URLs in "image" when provided in the source data; otherwise use "". Never invent image URLs.
3. For active live events ("type": "live"), include a valid permitted embed URL in "stream_embed" and set "status": "Live". For regular news ("type": "news"), set "stream_embed": "" and "status": "Verified" or "Unverified".
4. Write clear, short English headlines and summaries based only on the provided items.
5. Return ONLY a valid JSON array. No markdown fences (```json) and no extra text.

Schema per item:
{
  "id": "string",
  "type": "news" | "live",
  "location": "string",
  "date": "ISO-8601 UTC string",
  "status": "Live" | "Verified" | "Unverified",
  "headline": "string",
  "summary": "string",
  "image": "string",
  "stream_embed": "string",
  "primary_source": "string",
  "related_sources": ["string"]
}
""".strip()


def normalize_url(url: str) -> str:
    raw = (url or "").strip()
    if not raw:
        return ""
    try:
        parts = urlsplit(raw)
        clean_path = parts.path.rstrip("/") or "/"
        return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), clean_path, "", ""))
    except Exception:
        return raw.lower().rstrip("/")


def normalize_headline(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9\s]+", " ", (text or "").lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def make_id(norm_url: str, norm_headline: str) -> str:
    key = f"{norm_url}|{norm_headline}"
    return "news-" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]


def extract_image(entry: dict) -> str:
    for key in ("media_content", "media_thumbnail"):
        vals = entry.get(key) or []
        if isinstance(vals, list) and vals:
            url = (vals[0].get("url") or "").strip()
            if url:
                return url

    for enc in entry.get("enclosures") or []:
        url = (enc.get("href") or enc.get("url") or "").strip()
        mime = (enc.get("type") or "").lower()
        if url and ("image" in mime or url.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))):
            return url

    html_blob = " ".join(str(entry.get(k) or "") for k in ("summary", "description"))
    match = re.search(r'<img[^>]+src=["\']([^"\']+)["\']', html_blob, re.IGNORECASE)
    return match.group(1).strip() if match else ""


def load_existing_feed() -> list[dict]:
    if not FEED_PATH.exists():
        return []
    try:
        data = json.loads(FEED_PATH.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return data
    except Exception as exc:
        print(f"Warning: could not read feed.json: {exc}")
    return []


def collect_rss_entries(limit_per_feed: int = LIMIT_PER_FEED) -> list[dict]:
    items = []
    for _, default_location, url in RSS_FEEDS:
        parsed = feedparser.parse(url)
        for entry in parsed.entries[:limit_per_feed]:
            title = (entry.get("title") or "").strip()
            link = (entry.get("link") or "").strip()
            norm_u = normalize_url(link)
            norm_h = normalize_headline(title)
            summary = re.sub(
                r"<[^>]+>",
                "",
                (entry.get("summary") or entry.get("description") or ""),
            ).strip()
            if not title or not norm_u or not norm_h:
                continue

            items.append(
                {
                    "id": make_id(norm_u, norm_h),
                    "type": "news",
                    "location": default_location,
                    "date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "status": "Verified",
                    "headline": title,
                    "summary": summary[:400],
                    "image": extract_image(entry),
                    "stream_embed": "",
                    "primary_source": link,
                    "related_sources": [],
                }
            )
    return items


def clean_json_response(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def curate_chunk_with_gemini(client: genai.Client, chunk: list[dict]) -> list[dict]:
    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=f"{CURATOR_PROMPT}\n\nItems:\n{json.dumps(chunk, ensure_ascii=False)}",
        )
        raw = clean_json_response(response.text or "")
        parsed = json.loads(raw)
        if isinstance(parsed, list) and parsed:
            return parsed
    except Exception as exc:
        print(f"Gemini chunk fallback: {exc}")
    return chunk


def curate_with_gemini(entries: list[dict]) -> list[dict]:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key or not entries:
        return entries

    client = genai.Client(api_key=api_key)
    curated_all = []
    chunk_size = 60
    for i in range(0, len(entries), chunk_size):
        curated_all.extend(curate_chunk_with_gemini(client, entries[i : i + chunk_size]))
    return curated_all if curated_all else entries


def filter_unique_items(
    items: list[dict],
    seen_ids: set[str],
    seen_headlines: set[str],
    seen_urls: set[str],
    max_items: int | None = None,
) -> list[dict]:
    unique = []
    for item in items:
        if max_items is not None and len(unique) >= max_items:
            break
        headline = str(item.get("headline") or "").strip()
        url = str(item.get("primary_source") or "").strip()
        norm_h = normalize_headline(headline)
        norm_u = normalize_url(url)
        item_id = str(item.get("id") or "").strip() or make_id(norm_u, norm_h)

        if not norm_h and not norm_u:
            continue
        if item_id in seen_ids:
            continue
        if norm_h and norm_h in seen_headlines:
            continue
        if norm_u and norm_u in seen_urls:
            continue

        seen_ids.add(item_id)
        if norm_h:
            seen_headlines.add(norm_h)
        if norm_u:
            seen_urls.add(norm_u)

        item["id"] = item_id
        unique.append(item)
    return unique


def main() -> None:
    existing = load_existing_feed()
    seen_ids: set[str] = set()
    seen_headlines: set[str] = set()
    seen_urls: set[str] = set()

    clean_existing = filter_unique_items(
        existing, seen_ids, seen_headlines, seen_urls, max_items=MAX_TOTAL_FEED
    )

    candidates = collect_rss_entries(limit_per_feed=LIMIT_PER_FEED)
    new_items = filter_unique_items(
        candidates, seen_ids, seen_headlines, seen_urls, max_items=MAX_NEW_PER_RUN
    )

    if not new_items:
        print("No new unique items found.")
        return

    curated = curate_with_gemini(new_items)

    final_seen_ids: set[str] = set()
    final_seen_headlines: set[str] = set()
    final_seen_urls: set[str] = set()

    curated_unique = filter_unique_items(
        curated, final_seen_ids, final_seen_headlines, final_seen_urls
    )
    existing_unique = filter_unique_items(
        clean_existing, final_seen_ids, final_seen_headlines, final_seen_urls
    )

    merged = (curated_unique + existing_unique)[:MAX_TOTAL_FEED]
    FEED_PATH.write_text(
        json.dumps(merged, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"Added {len(curated_unique)} unique new items to feed.json (total: {len(merged)})."
    )


if __name__ == "__main__":
    main()
