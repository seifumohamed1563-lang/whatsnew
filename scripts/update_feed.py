#!/usr/bin/env python3
"""Concurrent RSS collector and optional Gemini 2.5 Flash summarizer for What'sNew."""

from __future__ import annotations

import concurrent.futures
import datetime
import email.utils
import hashlib
import html
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

FEED_FILE = Path("feed.json")
MAX_WORKERS = 12
REQUEST_TIMEOUT = 8
MAX_NEWS_ITEMS = 250
MAX_GEMINI_SUMMARIES_PER_RUN = 10
GEMINI_MODEL = "gemini-2.5-flash"

USER_AGENT = "WhatsNewBot/1.0 (+https://github.com/features/actions)"

# Public world news & sports RSS/Atom feeds
RSS_FEEDS: list[dict[str, str]] = [
    {"name": "BBC World", "url": "https://feeds.bbci.co.uk/news/world/rss.xml", "default_location": "Global"},
    {"name": "BBC Africa", "url": "https://feeds.bbci.co.uk/news/world/africa/rss.xml", "default_location": "Africa"},
    {"name": "BBC Sport", "url": "https://feeds.bbci.co.uk/sport/rss.xml", "default_location": "London"},
    {"name": "Al Jazeera", "url": "https://www.aljazeera.com/xml/rss/all.xml", "default_location": "Global"},
    {"name": "DW World", "url": "https://rss.dw.com/rdf/rss-en-world", "default_location": "Berlin"},
    {"name": "France 24", "url": "https://www.france24.com/en/rss", "default_location": "Paris"},
    {"name": "NPR World", "url": "https://feeds.npr.org/1004/rss.xml", "default_location": "Washington"},
    {"name": "NYT World", "url": "https://rss.nytimes.com/services/xml/rss/nyt/World.xml", "default_location": "Global"},
    {"name": "ESPN Top", "url": "https://www.espn.com/espn/rss/news", "default_location": "Global"},
    {"name": "ESPN Soccer", "url": "https://www.espn.com/espn/rss/soccer/news", "default_location": "Global"},
    {"name": "Sky Sports", "url": "https://www.skysports.com/rss/12040", "default_location": "London"},
    {"name": "UN News", "url": "https://news.un.org/feed/subscribe/en/news/all/rss.xml", "default_location": "New York"},
]

LOCATION_KEYWORDS: list[tuple[str, str]] = [
    ("addis ababa", "Addis Ababa"),
    ("ethiopia", "Addis Ababa"),
    ("london", "London"),
    ("uk", "London"),
    ("britain", "London"),
    ("washington", "Washington"),
    ("new york", "New York"),
    ("paris", "Paris"),
    ("berlin", "Berlin"),
    ("brussels", "Brussels"),
    ("kyiv", "Kyiv"),
    ("ukraine", "Kyiv"),
    ("moscow", "Moscow"),
    ("beijing", "Beijing"),
    ("tokyo", "Tokyo"),
    ("nairobi", "Nairobi"),
    ("cairo", "Cairo"),
    ("johannesburg", "Johannesburg"),
    ("doha", "Doha"),
    ("dubai", "Dubai"),
    ("jerusalem", "Jerusalem"),
    ("gaza", "Gaza"),
    ("new delhi", "New Delhi"),
    ("sydney", "Sydney"),
    ("rome", "Rome"),
    ("madrid", "Madrid"),
]

TAG_RE = re.compile(r"<[^>]+>")
WS_RE = re.compile(r"\s+")
IMG_SRC_RE = re.compile(r'<img[^>]+src=["\'](https?://[^"\']+)["\']', re.IGNORECASE)


def clean_text(raw: str | None, max_len: int = 420) -> str:
    if not raw:
        return ""
    unescaped = html.unescape(raw)
    stripped = TAG_RE.sub(" ", unescaped)
    normalized = WS_RE.sub(" ", stripped).strip()
    if len(normalized) > max_len:
        return normalized[: max_len - 1].rstrip() + "…"
    return normalized


def normalize_url(raw_url: str | None) -> str:
    if not raw_url:
        return ""
    candidate = raw_url.strip()
    parsed = urllib.parse.urlparse(candidate)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return ""
    return candidate


def canonical_url_key(url: str) -> str:
    parsed = urllib.parse.urlparse(url.strip())
    clean_query = urllib.parse.parse_qsl(parsed.query, keep_blank_values=False)
    filtered_query = [
        (k, v)
        for k, v in clean_query
        if not k.lower().startswith(("utm_", "at_", "fbclid", "gclid"))
    ]
    return urllib.parse.urlunparse(
        (
            parsed.scheme.lower(),
            parsed.netloc.lower(),
            parsed.path.rstrip("/") or "/",
            "",
            urllib.parse.urlencode(filtered_query),
            "",
        )
    )


def parse_iso_date(raw_date: str | None) -> str:
    now_iso = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if not raw_date:
        return now_iso
    text = raw_date.strip()
    if not text:
        return now_iso

    try:
        dt = email.utils.parsedate_to_datetime(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.timezone.utc)
        return dt.astimezone(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except (TypeError, ValueError):
        pass

    try:
        iso_candidate = text[:-1] + "+00:00" if text.endswith("Z") else text
        dt = datetime.datetime.fromisoformat(iso_candidate)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.timezone.utc)
        return dt.astimezone(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        return now_iso


def infer_location(headline: str, summary: str, default_location: str) -> str:
    combined = f"{headline} {summary}".lower()
    for keyword, label in LOCATION_KEYWORDS:
        if re.search(rf"\b{re.escape(keyword)}\b", combined):
            return label
    return default_location or "Global"


def local_name(tag: str) -> str:
    if "}" in tag:
        return tag.split("}", 1)[1].lower()
    return tag.lower()


def find_child_text(element: ET.Element, *names: str) -> str:
    target = set(names)
    for child in element:
        if local_name(child.tag) in target and child.text:
            return child.text.strip()
    return ""


def extract_image_url(item_el: ET.Element, raw_description: str) -> str:
    for child in item_el.iter():
        name = local_name(child.tag)
        if name in ("thumbnail", "content"):
            url = normalize_url(child.attrib.get("url"))
            medium = (child.attrib.get("medium") or "").lower()
            mime = (child.attrib.get("type") or "").lower()
            if url and (name == "thumbnail" or medium == "image" or mime.startswith("image/") or url.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))):
                return url
        if name == "enclosure":
            mime = (child.attrib.get("type") or "").lower()
            url = normalize_url(child.attrib.get("url"))
            if url and mime.startswith("image/"):
                return url

    match = IMG_SRC_RE.search(raw_description or "")
    if match:
        return normalize_url(match.group(1))
    return ""


def parse_feed_xml(xml_bytes: bytes, default_location: str) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    root = ET.fromstring(xml_bytes)

    # Support RSS 2.0 (<item>), RDF (<item>), and Atom (<entry>)
    entries = [el for el in root.iter() if local_name(el.tag) in ("item", "entry")]

    for entry in entries[:25]:
        headline = clean_text(find_child_text(entry, "title"), max_len=180)
        if not headline:
            continue

        raw_link = find_child_text(entry, "link")
        if not raw_link:
            for child in entry:
                if local_name(child.tag) == "link":
                    rel = (child.attrib.get("rel") or "alternate").lower()
                    href = child.attrib.get("href")
                    if href and rel in ("alternate", ""):
                        raw_link = href
                        break

        primary_source = normalize_url(raw_link)
        if not primary_source:
            continue

        raw_desc = (
            find_child_text(entry, "description", "summary")
            or find_child_text(entry, "encoded", "content")
        )
        summary = clean_text(raw_desc, max_len=360) or headline
        raw_date = find_child_text(entry, "pubdate", "published", "updated", "date")
        iso_date = parse_iso_date(raw_date)
        image_url = extract_image_url(entry, raw_desc)
        location = infer_location(headline, summary, default_location)
        digest = hashlib.sha256(canonical_url_key(primary_source).encode("utf-8")).hexdigest()[:16]

        items.append(
            {
                "id": f"news-{digest}",
                "type": "news",
                "location": location,
                "date": iso_date,
                "status": "Unverified",
                "headline": headline,
                "summary": summary,
                "image": image_url,
                "stream_embed": "",
                "primary_source": primary_source,
                "related_sources": [],
            }
        )

    return items


def fetch_single_feed(feed_meta: dict[str, str]) -> list[dict[str, Any]]:
    url = feed_meta["url"]
    default_location = feed_meta.get("default_location", "Global")
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/rss+xml, application/atom+xml, application/xml, text/xml;q=0.9, */*;q=0.8",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
            if resp.status >= 400:
                return []
            data = resp.read(2 * 1024 * 1024)
            return parse_feed_xml(data, default_location)
    except Exception:
        return []


def summarize_with_gemini(api_key: str, headline: str, snippet: str) -> str | None:
    """Summarize a news item using Gemini 2.5 Flash REST API. Returns None on failure."""
    endpoint = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{GEMINI_MODEL}:generateContent"
    )
    prompt = (
        "Summarize this news dispatch in 1 to 2 crisp, neutral, factual sentences "
        "(maximum 260 characters). Return plain text only.\n\n"
        f"Headline: {headline}\n"
        f"Details: {snippet}"
    )
    payload = json.dumps(
        {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": 120},
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        endpoint,
        data=payload,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
    )

    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        candidates = body.get("candidates") or []
        if not candidates:
            return None
        parts = candidates[0].get("content", {}).get("parts") or []
        text = " ".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()
        cleaned = clean_text(text, max_len=300)
        return cleaned or None
    except urllib.error.HTTPError as err:
        if err.code in (401, 403, 429):
            raise RuntimeError(f"Gemini quota/auth stop ({err.code})") from err
        return None
    except Exception:
        return None


def load_existing_feed(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        content = path.read_text(encoding="utf-8")
        data = json.loads(content)
        if isinstance(data, list):
            return [item for item in data if isinstance(item, dict)]
    except Exception:
        pass
    return []


def main() -> None:
    existing = load_existing_feed(FEED_FILE)

    # Preserve all existing "live" entries untouched at the top
    live_items = [item for item in existing if item.get("type") == "live"]
    existing_news = [item for item in existing if item.get("type") != "live"]

    seen_urls: set[str] = set()
    for item in live_items + existing_news:
        src = normalize_url(item.get("primary_source"))
        if src:
            seen_urls.add(canonical_url_key(src))

    fetched_batches: list[list[dict[str, Any]]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [executor.submit(fetch_single_feed, feed) for feed in RSS_FEEDS]
        for future in concurrent.futures.as_completed(futures):
            try:
                batch = future.result()
                if batch:
                    fetched_batches.append(batch)
            except Exception:
                continue

    new_items: list[dict[str, Any]] = []
    for batch in fetched_batches:
        for item in batch:
            key = canonical_url_key(item["primary_source"])
            if key in seen_urls:
                continue
            seen_urls.add(key)
            new_items.append(item)

    # Sort newly discovered items newest-first before applying optional Gemini summaries
    new_items.sort(key=lambda x: x.get("date", ""), reverse=True)

    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if gemini_key and new_items:
        summarized_count = 0
        for item in new_items[:MAX_GEMINI_SUMMARIES_PER_RUN]:
            try:
                ai_summary = summarize_with_gemini(
                    gemini_key, item["headline"], item["summary"]
                )
                if ai_summary:
                    item["summary"] = ai_summary
                    summarized_count += 1
            except RuntimeError:
                break

    combined_news = sorted(
        new_items + existing_news,
        key=lambda x: x.get("date", ""),
        reverse=True,
    )[:MAX_NEWS_ITEMS]

    final_feed = live_items + combined_news
    FEED_FILE.write_text(
        json.dumps(final_feed, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"Updated {FEED_FILE}: {len(live_items)} live, "
        f"{len(new_items)} new RSS items, {len(combined_news)} total news."
    )


if __name__ == "__main__":
    main()
