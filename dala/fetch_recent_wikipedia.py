"""Collect sentences from the newest Danish Wikipedia articles.

Goal: build a source corpus for a contamination-free DaLA version. Only articles
whose page was *created* recently are used, so their text cannot appear in
pre-training corpora collected before the creation date. Recent edits to old
articles are deliberately ignored: their text is mostly old.

The script walks the page-creation log backwards in time, starting at ``--end``
(default: now), until ``--target-sentences`` unique candidate sentences have
been collected (default: 10,000), or until ``--days`` is exhausted. The date of
the oldest article used is the contamination cutoff of the resulting corpus:
any model whose training data predates it cannot have seen these sentences.

Pipeline
    1. Page-creation log (``list=logevents&letype=create``, main namespace),
       newest first. Unlike ``list=recentchanges`` it is not limited to 30 days.
    2. Batched metadata on the creation revisions. Drops deleted pages,
       redirects, disambiguation pages and pages moved out of the main
       namespace. Flags articles declared as translations (e.g. the edit
       summary "Opretter artikel fra en:wiki" or the Content Translation tag)
       or as AI-generated (e.g. "Udarbejdet med AI"); both can be excluded.
       Articles created with the Content Translation tool, which pre-fills
       machine translation, are also flagged on their own and can be excluded
       while keeping the other translations (--exclude-machine-translations).
    3. Drops pages that may contain older text: targets of history merges,
       undeletions and imports since the window start (from the merge, delete
       and import logs).
    4. Per article: fetch the parsed HTML of the latest revision and keep only
       prose paragraphs (``<p>``). Infoboxes, lists, tables, captions,
       references and navboxes are dropped.
    5. Sentence splitting with NLTK Danish Punkt, plus a merge step for the
       few false breaks it makes after abbreviations such as "prof.".
    6. Every sentence is flagged ``is_candidate`` if it passes cheap DaLA-like
       filters; the target counts unique candidate sentences.

Usage (from the project root or from dala/):
    python dala/fetch_recent_wikipedia.py                          # 10k sentences
    python dala/fetch_recent_wikipedia.py --target-sentences 5000 --exclude-translations
    python dala/fetch_recent_wikipedia.py --target-sentences 0 --days 7  # fixed window

Wikimedia rate-limits clients that do not identify themselves to 10 requests
per minute. A User-Agent with contact info (email or URL) raises this to 200:
pass ``--user-agent "DaLA-wiki/0.1 (you@example.org)"`` or set the
``WIKIMEDIA_USER_AGENT`` environment variable (e.g. in envs.env).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import time
from pathlib import Path
from typing import Iterator, Sequence

import pandas as pd
import requests
from bs4 import BeautifulSoup, Tag
from dotenv import load_dotenv
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output" / "wikipedia"
DEFAULT_USER_AGENT = "DaLA-recent-wikipedia/0.1 (research script; python-requests)"
API_URL_TEMPLATE = "https://{lang}.wikipedia.org/w/api.php"
API_BATCH_SIZE = 50
MAX_RETRIES = 8
# Seconds between requests, matching Wikimedia's per-minute limits
# (10/min unidentified, 200/min with a compliant User-Agent).
SLEEP_UNIDENTIFIED = 6.0
SLEEP_IDENTIFIED = 0.3

# Sections whose paragraphs are not running prose about the topic.
SKIP_SECTIONS = {
    "referencer", "kilder", "noter", "fodnoter", "eksterne henvisninger",
    "eksterne links", "se også", "litteratur", "bibliografi", "diskografi",
    "filmografi", "værker", "udgivelser",
}

# Parts of a paragraph that should not end up in the sentence text.
REMOVE_SELECTORS = [
    "sup.reference", "sup.noprint", ".mw-ref", ".noprint", ".mw-editsection",
    "#coordinates", "style", "script",
]
# Paragraphs containing these elements are dropped entirely (formulae, etc.).
DROP_PARAGRAPH_SELECTORS = [".mwe-math-element", "math"]

# Edit summaries / tags that declare a translated article.
TRANSLATION_COMMENT_RE = re.compile(
    r"\b(?:fra|from)\s+\[*:?[a-z]{2,3}(?:-[a-z]+)?:\s*(?:wiki|wikipedia)\b"
    r"|\boversat\b|\boversæt\w*|\btranslat\w*",
    re.IGNORECASE,
)
TRANSLATION_TAGS = {"contenttranslation", "contenttranslation-v2"}
# Edit summaries that declare the use of generative AI (e.g. "Udarbejdet med AI").
AI_COMMENT_RE = re.compile(
    r"\b(?:AI|KI|LLM|ChatGPT|GPT-?\d*|Claude|Gemini|Copilot|sprogmodel\w*)\b"
    r"|kunstig intelligens",
    re.IGNORECASE,
)
# Without a user-written summary MediaWiki fills in the start of the page text;
# such summaries must not be searched for declarations.
AUTO_SUMMARY_PREFIXES = ('Oprettede siden med "', 'Created page with "')

# Danish Punkt already handles ordinals ("Christian 4. blev"), initials
# ("H.C. Andersen") and most abbreviations. These are abbreviations (lowercase,
# without the final period) that can never end a sentence, so a break right
# after them is always wrong. Units such as "kr." or "mio." are deliberately
# not listed: they often do end a sentence.
NON_FINAL_ABBREVIATIONS = {
    "bl.a", "ca", "cand", "dr", "dvs", "f.eks", "fr", "hhv", "hr", "iflg", "ift",
    "jf", "jvf", "kl", "matr", "mht", "nr", "nuv", "nuvr", "pga", "prof", "sankt",
    "sk", "skt", "sml", "st", "tidl", "vedr", "vha",
}
ABBREVIATION_TAIL_RE = re.compile(r"(?:^|[\s(\[\"'])([\w.]+)\.$")
WHITESPACE_RE = re.compile(r"\s+")
SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:!?)])")


# --------------------------------------------------------------------------- #
# MediaWiki API client
# --------------------------------------------------------------------------- #
class WikiApi:
    """Minimal, polite (serial, rate-limited, retrying) MediaWiki API client."""

    def __init__(self, lang: str, user_agent: str, sleep: float) -> None:
        self.url = API_URL_TEMPLATE.format(lang=lang)
        self.session = requests.Session()
        self.session.headers["User-Agent"] = user_agent
        self.sleep = sleep
        self._last_request = 0.0

    def get(self, **params) -> dict:
        params = {"format": "json", "formatversion": 2, "maxlag": 5, **params}
        for attempt in range(MAX_RETRIES):
            wait = self._last_request + self.sleep - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._last_request = time.monotonic()

            try:
                response = self.session.get(self.url, params=params, timeout=60)
            except requests.RequestException:
                if attempt == MAX_RETRIES - 1:
                    raise
                time.sleep(2**attempt)
                continue

            if response.status_code in (429, 500, 502, 503, 504):
                time.sleep(float(response.headers.get("Retry-After", 2**attempt)))
                continue
            response.raise_for_status()
            data = response.json()

            error = data.get("error")
            if error and error.get("code") == "maxlag":
                time.sleep(float(response.headers.get("Retry-After", 5)))
                continue
            if error:
                raise RuntimeError(f"MediaWiki API error: {error}")
            return data
        raise RuntimeError(f"MediaWiki API request failed after {MAX_RETRIES} attempts: {params}")

    def iter_logevents(self, end: dt.datetime, **params) -> Iterator[dict]:
        """Yield log events newest first, starting at ``end`` and going back."""
        params = {
            "action": "query", "list": "logevents", "lelimit": "max", "ledir": "older",
            "lestart": to_mw_timestamp(end), **params,
        }
        while True:
            data = self.get(**params)
            yield from data["query"]["logevents"]
            if "continue" not in data:
                return
            params.update(data["continue"])


def to_mw_timestamp(value: dt.datetime) -> str:
    return value.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_mw_timestamp(value: str) -> dt.datetime:
    return dt.datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)


# --------------------------------------------------------------------------- #
# Steps 1-3: find articles created recently, with no older text in them
# --------------------------------------------------------------------------- #
def iter_creation_batches(
    api: WikiApi, end: dt.datetime, limit: dt.datetime | None
) -> Iterator[list[dict]]:
    """Main-namespace page creations, newest first, in batches of API_BATCH_SIZE."""
    params = {"letype": "create", "lenamespace": 0, "leprop": "ids|title|timestamp"}
    if limit is not None:
        params["leend"] = to_mw_timestamp(limit)

    batch: list[dict] = []
    for event in api.iter_logevents(end, **params):
        batch.append(event)
        if len(batch) == API_BATCH_SIZE:
            yield batch
            batch = []
    if batch:
        yield batch


def resolve_articles(api: WikiApi, events: list[dict], stats: dict[str, int]) -> list[dict]:
    """Resolve creation events to their current pages; keep real articles only."""
    revids = []
    for event in events:
        if event.get("pageid", 0) == 0 or not event.get("revid"):
            stats["deleted"] += 1
        else:
            revids.append(event["revid"])
    if not revids:
        return []

    data = api.get(
        action="query",
        revids="|".join(map(str, revids)),
        prop="info|pageprops|revisions",
        ppprop="disambiguation",
        rvprop="ids|timestamp|user|comment|tags|size",
    )
    query = data.get("query", {})
    stats["deleted"] += len(query.get("badrevids", {}))

    log_titles = {event["revid"]: event["title"] for event in events if event.get("revid")}
    articles = []
    for page in query.get("pages", []):
        if page.get("missing"):
            stats["deleted"] += 1
        elif page["ns"] != 0:
            stats["not_main_namespace"] += 1
        elif page.get("redirect"):
            stats["redirect"] += 1
        elif "disambiguation" in page.get("pageprops", {}):
            stats["disambiguation"] += 1
        else:
            creation = page["revisions"][0]
            comment = creation.get("comment", "")
            summary = "" if comment.startswith(AUTO_SUMMARY_PREFIXES) else comment
            tags = creation.get("tags", [])
            articles.append({
                "page_id": page["pageid"],
                "title": page["title"],
                "title_at_creation": log_titles.get(creation["revid"], page["title"]),
                "created_at": creation["timestamp"],
                "creation_revid": creation["revid"],
                "creation_user": creation.get("user"),
                "creation_comment": comment,
                "creation_tags": tags,
                "latest_revid": page["lastrevid"],
                "length_bytes": page["length"],
                "is_translation": bool(
                    TRANSLATION_COMMENT_RE.search(summary) or TRANSLATION_TAGS & set(tags)
                ),
                # Created with the Content Translation tool, which pre-fills machine translation.
                "is_machine_translation": bool(TRANSLATION_TAGS & set(tags)),
                "is_ai_declared": bool(AI_COMMENT_RE.search(summary)),
            })
    return sorted(articles, key=lambda a: a["created_at"], reverse=True)


class OlderHistoryTracker:
    """Titles of pages that may hold text older than their creation date.

    A page created inside the window can still receive older revisions through
    a history merge, an undeletion or an import. Such events are read from the
    logs, from now back to the oldest creation date processed so far.
    """

    LOGS = [
        {"letype": "merge", "leprop": "title|timestamp|details"},
        {"leaction": "delete/restore", "leprop": "title|timestamp"},
        {"letype": "import", "leprop": "title|timestamp"},
    ]

    def __init__(self, api: WikiApi) -> None:
        now = dt.datetime.now(dt.timezone.utc)
        self.streams = [api.iter_logevents(now, lenamespace=0, **log) for log in self.LOGS]
        self.pending: list[dict | None] = [None] * len(self.streams)
        self.titles: set[str] = set()

    def covered_since(self, since: dt.datetime) -> set[str]:
        """Read every log back to ``since`` and return the affected titles."""
        for idx, stream in enumerate(self.streams):
            while True:
                event = self.pending[idx] or next(stream, None)
                self.pending[idx] = None
                if event is None:
                    break
                if parse_mw_timestamp(event["timestamp"]) < since:
                    self.pending[idx] = event  # keep it for a later, older ``since``
                    break
                self.titles.add(event["title"])
                dest = event.get("params", {}).get("dest_title")
                if dest:
                    self.titles.add(dest)
        return self.titles


# --------------------------------------------------------------------------- #
# Step 4: prose extraction from parsed HTML
# --------------------------------------------------------------------------- #
def fetch_article_html(api: WikiApi, revid: int) -> str:
    data = api.get(
        action="parse", oldid=revid, prop="text",
        disablelimitreport=1, disableeditsection=1, disabletoc=1,
    )
    return data["parse"]["text"]


def clean_text(text: str) -> str:
    text = text.replace("\xa0", " ").replace("​", "").replace("­", "")
    text = WHITESPACE_RE.sub(" ", text).strip()
    # Removing references can leave "word ." or "word ,"
    return SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)


def extract_paragraphs(html: str) -> list[dict]:
    """Return the prose paragraphs of an article with the section they belong to."""
    soup = BeautifulSoup(html, "html.parser")
    root = soup.select_one(".mw-parser-output") or soup
    paragraphs: list[dict] = []
    section = ""

    for child in root.find_all(recursive=False):
        if not isinstance(child, Tag):
            continue
        heading = None
        if "mw-heading" in (child.get("class") or []):
            heading = child.find(re.compile(r"^h[2-6]$"))
        elif re.fullmatch(r"h[2-6]", child.name or ""):
            heading = child
        if heading is not None:
            # Only level-2 headings define the top-level section we filter on.
            if heading.name == "h2":
                section = clean_text(heading.get_text())
            continue

        if child.name != "p" or section.lower() in SKIP_SECTIONS:
            continue
        if any(child.select_one(sel) for sel in DROP_PARAGRAPH_SELECTORS):
            continue
        for selector in REMOVE_SELECTORS:
            for element in child.select(selector):
                element.decompose()

        text = clean_text(child.get_text())
        if text:
            paragraphs.append({"section": section, "text": text})

    return paragraphs


# --------------------------------------------------------------------------- #
# Step 5: sentence splitting
# --------------------------------------------------------------------------- #
def build_sentence_splitter():
    try:
        from nltk.tokenize import sent_tokenize
    except ImportError as exc:
        raise ImportError("nltk is required: pip install -r requirements.txt") from exc

    try:
        sent_tokenize("Dette er en test. Her er en til.", language="danish")
    except LookupError:
        import nltk

        nltk.download("punkt_tab", quiet=True)

    return lambda text: sent_tokenize(text, language="danish")


def is_false_break(previous: str) -> bool:
    """True if ``previous`` ends with an abbreviation that cannot end a sentence."""
    match = ABBREVIATION_TAIL_RE.search(previous.rstrip())
    return bool(match and match.group(1).lower() in NON_FINAL_ABBREVIATIONS)


def split_sentences(text: str, splitter) -> list[str]:
    merged: list[str] = []
    for sentence in splitter(text):
        sentence = sentence.strip()
        if not sentence:
            continue
        if merged and is_false_break(merged[-1]):
            merged[-1] = f"{merged[-1]} {sentence}"
        else:
            merged.append(sentence)
    return merged


# --------------------------------------------------------------------------- #
# Step 6: cheap DaLA-like candidate filters (no spaCy needed)
# --------------------------------------------------------------------------- #
def is_candidate_sentence(sentence: str, min_words: int, max_chars: int) -> bool:
    """Mirror the filters of create_dala.py that can be checked without POS tags."""
    if len(sentence) > max_chars or len(sentence.split()) < min_words:
        return False
    if not (sentence[0].isupper() or sentence[0].isdigit()):  # also rejects leading punctuation
        return False
    if sentence[-1] not in ".!?":
        return False
    if sentence.count('"') % 2 or sentence.count("(") != sentence.count(")"):
        return False
    if sentence.count("=") > 1 or "SLUTORD" in sentence:
        return False
    return True


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def collect(
    api: WikiApi,
    end: dt.datetime,
    limit: dt.datetime | None,
    target_sentences: int,
    exclude_translations: bool,
    exclude_ai_declared: bool,
    min_words: int,
    max_chars: int,
    exclude_machine_translations: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Walk back from ``end`` until the target or ``limit`` is reached."""
    stats = dict.fromkeys(
        ["creations", "deleted", "redirect", "disambiguation", "not_main_namespace",
         "translation", "machine_translation", "ai_declared", "older_history", "fetch_error",
         "no_prose"], 0,
    )
    splitter = build_sentence_splitter()
    history = OlderHistoryTracker(api)
    seen_pages: set[int] = set()
    seen_candidates: set[str] = set()
    article_rows: list[dict] = []
    sentence_rows: list[dict] = []
    oldest_created_at: str | None = None

    progress = tqdm(total=target_sentences or None, unit="sent", desc="Candidate sentences")
    done = False
    for events in iter_creation_batches(api, end, limit):
        stats["creations"] += len(events)
        articles = resolve_articles(api, events, stats)
        if not articles:
            continue
        older_titles = history.covered_since(parse_mw_timestamp(articles[-1]["created_at"]))

        for article in articles:
            if article["page_id"] in seen_pages:
                continue
            seen_pages.add(article["page_id"])
            if article["is_translation"]:
                stats["translation"] += 1
                if exclude_translations:
                    continue
            if article["is_machine_translation"]:
                stats["machine_translation"] += 1
                if exclude_machine_translations:
                    continue
            if article["is_ai_declared"]:
                stats["ai_declared"] += 1
                if exclude_ai_declared:
                    continue
            if {article["title"], article["title_at_creation"]} & older_titles:
                stats["older_history"] += 1
                continue

            try:
                paragraphs = extract_paragraphs(fetch_article_html(api, article["latest_revid"]))
            except (requests.RequestException, RuntimeError, KeyError) as exc:
                tqdm.write(f"WARNING: skipping {article['title']!r}: {exc}")
                stats["fetch_error"] += 1
                continue
            if not paragraphs:
                stats["no_prose"] += 1
                continue

            n_sentences = n_new_candidates = 0
            for paragraph_idx, paragraph in enumerate(paragraphs):
                for sentence in split_sentences(paragraph["text"], splitter):
                    is_candidate = is_candidate_sentence(sentence, min_words, max_chars)
                    is_duplicate = is_candidate and sentence in seen_candidates
                    if is_candidate and not is_duplicate:
                        seen_candidates.add(sentence)
                        n_new_candidates += 1
                    sentence_rows.append({
                        "text": sentence,
                        "page_id": article["page_id"],
                        "revid": article["latest_revid"],
                        "title": article["title"],
                        "created_at": article["created_at"],
                        "section": paragraph["section"],
                        "paragraph_idx": paragraph_idx,
                        "sentence_idx": n_sentences,
                        "n_words": len(sentence.split()),
                        "is_translation": article["is_translation"],
                        "is_machine_translation": article["is_machine_translation"],
                        "is_ai_declared": article["is_ai_declared"],
                        "is_candidate": is_candidate,
                        "is_duplicate": is_duplicate,
                    })
                    n_sentences += 1

            article_rows.append({
                **article,
                "text": "\n\n".join(p["text"] for p in paragraphs),
                "n_paragraphs": len(paragraphs),
                "n_sentences": n_sentences,
                "n_new_candidates": n_new_candidates,
            })
            oldest_created_at = article["created_at"]
            progress.update(n_new_candidates)
            progress.set_postfix(articles=len(article_rows), oldest=oldest_created_at[:10])

            if target_sentences and len(seen_candidates) >= target_sentences:
                done = True
                break
        if done:
            break
    progress.close()

    stats["articles"] = len(article_rows)
    stats["candidate_sentences"] = len(seen_candidates)
    stats["target_reached"] = bool(target_sentences) and len(seen_candidates) >= target_sentences
    # The window covered by the corpus: back to the creation of the oldest article
    # used (or to ``limit`` if every creation up to it was processed).
    if done or limit is None:
        stats["window_start"] = oldest_created_at
    else:
        stats["window_start"] = to_mw_timestamp(limit)
    stats["window_end"] = to_mw_timestamp(end)
    return pd.DataFrame(article_rows), pd.DataFrame(sentence_rows), stats


def print_summary(
    sentences_df: pd.DataFrame, stats: dict, exclude_translations: bool, exclude_ai_declared: bool,
    exclude_machine_translations: bool = False,
) -> float:
    """Print the collection statistics and return the window length in days."""
    print("\n=== Page creations examined ===")
    print(f"  creations in log:          {stats['creations']:>8,}")
    for key in ["deleted", "redirect", "disambiguation", "not_main_namespace"]:
        print(f"  - {key:<24}{stats[key]:>8,}")
    for key, label, excluded in [
        ("translation", "declared translations:  ", exclude_translations),
        ("machine_translation", "  of which Content Transl.", exclude_machine_translations
                                or exclude_translations),
        ("ai_declared", "declared AI-generated:  ", exclude_ai_declared),
    ]:
        note = " (excluded)" if excluded else " (kept, flagged)"
        print(f"  {label}   {stats[key]:>8,}{note}")
    for key in ["older_history", "fetch_error", "no_prose"]:
        print(f"  - {key:<24}{stats[key]:>8,}")
    print(f"  articles with prose:       {stats['articles']:>8,}")

    if sentences_df.empty or stats["window_start"] is None:
        print("\nNo sentences extracted.")
        return 0.0

    start = parse_mw_timestamp(stats["window_start"])
    end = parse_mw_timestamp(stats["window_end"])
    days = max((end - start).total_seconds() / 86400, 1e-9)
    candidates = sentences_df[sentences_df.is_candidate & ~sentences_df.is_duplicate]
    rows = [
        ("all sentences", sentences_df),
        ("candidate sentences (unique)", candidates),
        ("  of which non-translated", candidates[~candidates.is_translation]),
        ("  of which no Content Transl.", candidates[~candidates.is_machine_translation]),
        ("  of which not AI-declared", candidates[~candidates.is_ai_declared]),
    ]
    print(f"\n=== Window: {stats['window_start']} -> {stats['window_end']} ({days:.1f} days) ===")
    if not stats["target_reached"] and stats.get("target"):
        print(f"  NOTE: target of {stats['target']:,} not reached within --days")
    print(f"  {'':<30}{'total':>10}{'per day':>10}{'words':>12}")
    for name, frame in rows:
        print(f"  {name:<30}{len(frame):>10,}{len(frame) / days:>10.1f}{int(frame.n_words.sum()):>12,}")
    print(f"\n  median words per candidate sentence: {candidates.n_words.median():.0f}")
    print(f"  contamination cutoff: models trained on data up to {stats['window_start'][:10]}")
    print("  cannot have seen this text (translations may still share content with their source).")
    return days


def parse_end(value: str | None) -> dt.datetime:
    if value is None:
        return dt.datetime.now(dt.timezone.utc).replace(microsecond=0)
    parsed = dt.datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    return parsed


def parse_args(args: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--target-sentences", type=int, default=10_000,
                        help="Stop once this many unique candidate sentences are collected "
                             "(default: 10000; 0 = no target, use the whole --days window).")
    parser.add_argument("--days", type=float, default=None,
                        help="Maximum window size in days, counted back from --end "
                             "(default: no limit when a target is set).")
    parser.add_argument("--end", default=None,
                        help="Window end as ISO date/datetime in UTC (default: now). "
                             "Fix it for reproducible runs, e.g. 2026-11-24.")
    parser.add_argument("--lang", default="da", help="Wikipedia language code (default: da).")
    parser.add_argument("--exclude-translations", action="store_true",
                        help="Drop articles whose creation summary/tags declare a translation.")
    parser.add_argument("--exclude-machine-translations", action="store_true",
                        help="Drop only articles created with the Content Translation tool "
                             "(contenttranslation tags), which pre-fills machine translation.")
    parser.add_argument("--exclude-ai-declared", action="store_true",
                        help="Drop articles whose creation summary declares the use of AI.")
    parser.add_argument("--min-words", type=int, default=5,
                        help="Minimum whitespace-separated words for a candidate sentence "
                             "(create_dala.py keeps > 5 spaCy tokens, punctuation included, "
                             "so 5 words + final period pass; default: 5).")
    parser.add_argument("--max-chars", type=int, default=5000,
                        help="Maximum characters for a candidate sentence (default: 5000).")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                        help=f"Output directory (default: {DEFAULT_OUTPUT_DIR}).")
    parser.add_argument("--user-agent", default=None,
                        help="User-Agent header with contact info (default: $WIKIMEDIA_USER_AGENT).")
    parser.add_argument("--sleep", type=float, default=None,
                        help=f"Seconds between API requests (default: {SLEEP_IDENTIFIED} with a "
                             f"custom User-Agent, {SLEEP_UNIDENTIFIED} without).")
    parsed = parser.parse_args(args)
    if parsed.target_sentences <= 0 and parsed.days is None:
        parser.error("--days is required when --target-sentences is 0")
    return parsed


def main(args: Sequence[str] | None = None) -> None:
    load_dotenv(PROJECT_ROOT / "envs.env")
    parsed = parse_args(args)

    user_agent = parsed.user_agent or os.getenv("WIKIMEDIA_USER_AGENT") or DEFAULT_USER_AGENT
    identified = user_agent != DEFAULT_USER_AGENT
    sleep = parsed.sleep if parsed.sleep is not None else (
        SLEEP_IDENTIFIED if identified else SLEEP_UNIDENTIFIED
    )
    if not identified:
        print("WARNING: no User-Agent with contact info set. Wikimedia limits such clients to "
              "10 requests/min, so this will be slow (~1 article per 6 s). Set "
              "WIKIMEDIA_USER_AGENT='DaLA-wiki/0.1 (you@example.org)' in envs.env or pass "
              "--user-agent to get 200 requests/min.\n")

    end = parse_end(parsed.end)
    limit = end - dt.timedelta(days=parsed.days) if parsed.days is not None else None
    api = WikiApi(parsed.lang, user_agent, sleep=sleep)
    target_desc = f"{parsed.target_sentences:,} candidate sentences" if parsed.target_sentences else "no target"
    limit_desc = to_mw_timestamp(limit) if limit else "no limit"
    print(f"Walking back from {to_mw_timestamp(end)} ({target_desc}; oldest: {limit_desc})")

    articles_df, sentences_df, stats = collect(
        api, end, limit,
        target_sentences=parsed.target_sentences,
        exclude_translations=parsed.exclude_translations,
        exclude_ai_declared=parsed.exclude_ai_declared,
        min_words=parsed.min_words,
        max_chars=parsed.max_chars,
        exclude_machine_translations=parsed.exclude_machine_translations,
    )
    stats["target"] = parsed.target_sentences
    stats["exclude_translations"] = parsed.exclude_translations
    stats["exclude_machine_translations"] = parsed.exclude_machine_translations
    stats["exclude_ai_declared"] = parsed.exclude_ai_declared
    stats["days"] = print_summary(
        sentences_df, stats, parsed.exclude_translations, parsed.exclude_ai_declared,
        parsed.exclude_machine_translations,
    )

    if stats["window_start"] is None:
        return
    parsed.output_dir.mkdir(parents=True, exist_ok=True)
    start = parse_mw_timestamp(stats["window_start"])
    stem = f"{parsed.lang}wiki_new_{start:%Y%m%d}_{end:%Y%m%d}"
    articles_path = parsed.output_dir / f"{stem}_articles.parquet"
    sentences_path = parsed.output_dir / f"{stem}_sentences.parquet"
    stats_path = parsed.output_dir / f"{stem}_stats.json"
    articles_df.to_parquet(articles_path, index=False)
    sentences_df.to_parquet(sentences_path, index=False)
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    print(f"\nSaved {len(articles_df):,} articles to {articles_path}")
    print(f"Saved {len(sentences_df):,} sentences to {sentences_path}")
    print(f"Saved run statistics to {stats_path}")


if __name__ == "__main__":
    main()
