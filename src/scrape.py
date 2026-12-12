"""Scrape the text of every website: the homepage and a few inner pages. Resumable.

From the notebook:  from src.scrape import scrape; scrape(domains)
From a terminal (keeps running if the notebook closes), in the project folder:
    python -m src.scrape                          # everything not yet visited; Ctrl+C to stop, run again to continue
    python -m src.scrape --hours 2                # stop after 2 hours
    python -m src.scrape --retry "http 429" --workers 1 --processes 1   # second pass: rate-limited sites, one at a time

Each website: data/texts/<domain>.json = {"domain", "pages": [{"url", "source", "text"}, ...]}
Each visit:   one line of a log, data/scrape_log*.jsonl, written at once (the scrape resumes from them).
              Every process writes its own log (scrape_log_0.jsonl, scrape_log_1.jsonl, ...): no two write to one file.
"""

import json
import multiprocessing
import random
import re
import signal
import time
import warnings
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime
from pathlib import Path
from urllib.parse import urldefrag, urljoin, urlparse
from urllib.robotparser import RobotFileParser

import requests
import tldextract
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

# =====================================================================================================
# Part A's polite fetcher (greek_crawl.ipynb), copied unchanged:
#   domain_of, decode, visible_text, read_body, make_get, fetch_homepage, links_of
# =====================================================================================================

# --- Identity: an honest User-Agent, not a disguised browser ---
BOT_NAME = "AUEBGreekCrawl"
HEADERS = {"User-Agent": f"{BOT_NAME}/1.0 (student project, Practical Data Science, AUEB)"}

# --- Politeness ---
DELAY = 1.0            # seconds between two requests to the same website (rule: at most 1 per second)
TIMEOUT = (5, 10)      # seconds to connect, seconds to answer; without it a slow server freezes a worker
MAX_REDIRECTS = 5      # http -> https -> www -> ... more than this is a loop
MAX_BYTES = 2_000_000  # read at most 2 MB of a page: a page that streams (e.g. a radio) never ends
MAX_SECONDS = 20       # and for at most 20 s: a server that sends a few bytes at a time would hold a worker for minutes

# --- HTML parser: lxml is 5-10x faster than Python's own html.parser, if it is installed ---
try:
    BeautifulSoup("", "lxml")
    PARSER = "lxml"
except Exception:      # bs4.FeatureNotFound
    PARSER = "html.parser"
# XHTML pages start like XML (<?xml ...?>); reading them as HTML is what we want, so no warning
warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

# Domain extraction with the suffix list shipped with tldextract (no download: the same result on every run)
extract = tldextract.TLDExtract(suffix_list_urls=())

META_CHARSET = re.compile(rb"""<meta[^>]+charset=["']?([\w-]+)""", re.IGNORECASE)
# robots.txt rules that end in *: "Disallow: /*" means "Disallow: /", but Python's parser reads the * literally
TRAILING_STAR = re.compile(r"^(\s*(?:dis)?allow\s*:\s*)(\S*?)\*+\s*$", re.IGNORECASE)
SKIP_FILES = re.compile(r"\.(pdf|jpe?g|png|gif|svg|webp|ico|zip|rar|mp3|mp4|avi|docx?|xlsx?|pptx?)$", re.IGNORECASE)


def domain_of(url):
    """The website a URL belongs to: https://blog.news.gr/a -> news.gr ('' for IP addresses).

    A Greek domain can be written in Greek (ελληνικά.ελ) or in punycode (xn--hxargifdar.xn--qxam):
    the same website, so we keep one form, the Greek one, and it is never counted twice.
    """
    domain = extract(url).top_domain_under_public_suffix.lower()
    try:   # punycode decoded label by label, not with the "idna" codec: that one turns ς into σ, another domain
        return ".".join(l[4:].encode("ascii").decode("punycode") if l.startswith("xn--") else l
                        for l in domain.split("."))
    except UnicodeError:                   # a broken xn-- label: keep it as it was written
        return domain


def decode(response):
    """The body as text, with the right encoding.

    Without a charset in the header, requests assumes ISO-8859-1 and Greek turns into
    mojibake. Then we trust, in order: a <meta charset> in the page, a guess from the bytes.
    """
    if "charset" in response.headers.get("content-type", "").lower():
        return response.text
    meta = META_CHARSET.search(response.content[:4096])
    response.encoding = meta.group(1).decode("ascii") if meta else response.apparent_encoding
    try:
        return response.text
    except LookupError:                                    # an unknown name in <meta charset>
        response.encoding = response.apparent_encoding
        return response.text


def visible_text(page):
    """Drop <script>, <style> and all tags, keep the visible text.

    page: the HTML as text, or a page already parsed with BeautifulSoup.
    """
    soup = page if isinstance(page, BeautifulSoup) else BeautifulSoup(page, PARSER)
    for tag in soup(["script", "style"]):
        tag.decompose()
    return soup.get_text(" ", strip=True)                 # " ": words in different tags do not merge


def read_body(r):
    """The body of a response: at most MAX_BYTES, in at most MAX_SECONDS (TIMEOUT only limits each wait)."""
    body, deadline = b"", time.monotonic() + MAX_SECONDS
    for chunk in r.iter_content(64 * 1024):   # decompressed (gzip) as it arrives
        body += chunk
        if len(body) >= MAX_BYTES or time.monotonic() > deadline:
            break
    return body[:MAX_BYTES]


def make_get():
    """A get(url) for ONE website visit: requests at least DELAY seconds apart.

    Redirects are followed by hand, each one paced: requests would follow them instantly,
    which means several requests to the same site within one second.
    """
    last = 0.0
    session = requests.Session()           # one connection kept open for the whole visit: no new handshake per request
    session.headers.update(HEADERS)

    def get(url):
        nonlocal last
        site = domain_of(url)
        for _ in range(MAX_REDIRECTS + 1):
            time.sleep(max(0.0, last + DELAY - time.monotonic()))
            last = time.monotonic()
            r = session.get(url, timeout=TIMEOUT, allow_redirects=False, stream=True)
            r._content = read_body(r)
            r.close()
            if not r.is_redirect:
                return r
            url = urljoin(url, r.headers["location"])
            if domain_of(url) != site:     # another website: we do not follow it
                r.url = url
                return r                   # the caller sees r.url on another website: 'moved'
        raise requests.TooManyRedirects(url)

    return get


def fetch_homepage(domain, get):
    """robots.txt first, then the homepage. Returns (status, url, html, robots).

    status: 'ok', 'down', 'robots' (we are not allowed), 'moved' (redirects to another
    website), 'http <code>' or 'not html'. html is None unless status is 'ok'.
    """
    for base in (f"https://{domain}", f"https://www.{domain}", f"http://{domain}", f"http://www.{domain}"):
        try:
            r = get(base + "/robots.txt")
        except Exception:                      # no answer at this address: try the next one
            continue
        if domain_of(r.url) != domain:         # already robots.txt sends us to another website
            return "moved", r.url, None, None
        robots = RobotFileParser()
        if r.status_code in (401, 403):        # robots.txt forbidden to us: all forbidden (as urllib's own read() does)
            robots.disallow_all = True
        else:
            lines = r.text.splitlines() if r.status_code == 200 else []      # no robots.txt: all allowed
            # Python's parser reads "Disallow: /?" (URLs with a query) as "Disallow: /" (the whole site).
            # We never fetch URLs with a query, so rules about queries do not concern us.
            lines = [line.split("#")[0] for line in lines]                    # comments out
            # A trailing * adds nothing to a prefix rule ("/private*" = "/private"), but Python's parser has no
            # wildcards: it would read "Disallow: /*" literally and allow the whole site, so we drop the *.
            lines = [TRAILING_STAR.sub(lambda m: m.group(1) + (m.group(2) or "/"), line) for line in lines]
            robots.parse([line for line in lines if "?" not in line])
        home = urljoin(r.url, "/")             # robots.txt may have redirected us, e.g. to https://www.
        if not robots.can_fetch(BOT_NAME, home):
            return "robots", home, None, robots
        try:
            r = get(home)
        except Exception:
            return "down", home, None, robots
        if domain_of(r.url) != domain:
            return "moved", r.url, None, robots
        if r.status_code != 200:
            return f"http {r.status_code}", r.url, None, robots
        if "html" not in r.headers.get("content-type", "").lower():
            return "not html", r.url, None, robots
        return "ok", r.url, decode(r), robots
    return "down", f"https://{domain}/", None, None


def links_of(soup, page_url):
    """Every link of a page as an absolute URL, without #fragment; http(s) pages only, no files."""
    links = set()
    for a in soup.find_all("a", href=True):
        try:
            url, _ = urldefrag(urljoin(page_url, a["href"].strip()))
            parts = urlparse(url)
        except ValueError:                     # a broken href, e.g. "http://[oops"
            continue
        if parts.scheme in ("http", "https") and not SKIP_FILES.search(parts.path):
            links.add(url)
    return links

# =====================================================================================================
# The scraper: the homepage and a few inner pages of every website of the list (no crawling)
# =====================================================================================================

# --- Settings of the scrape ---
DOMAINS_FILE = Path("data/domains_clean.csv")  # the merged, cleaned and deduplicated list (input)
TEXTS_DIR = Path("data/texts")                 # the scraped text: one JSON file per website, with all its pages
LOG_FILE = Path("data/scrape_log.jsonl")       # one line per visited website: the scrape resumes from it
                                               # (with several processes: scrape_log_0.jsonl, scrape_log_1.jsonl, ...)
PART_A_TEXTS = Path("part_a/data/texts")       # homepage texts saved by our Part A crawler: reused when present
WORKERS = 128          # websites scraped at the same time (each by a single worker); they mostly wait for the network
PROCESSES = 8          # the workers are split among this many processes: one Python process turns HTML into text
                       # on one CPU core only, which was the bottleneck (~190 websites/min with 1 process)
INNER_PAGES = 5        # inner pages read per website, besides the homepage
SEED = 2026            # the order of the scrape is random with this seed: any part scraped is a random sample

# Pages that say nothing about the topic of a website: accounts, carts, legal text, feeds, other languages.
# shortcut: a fixed list of path words, English and transliterated; extend it if the EDA shows other boilerplate pages
SKIP_PAGES = re.compile(r"/(log-?in|sign-?in|sign-?up|register|account|my-account|cart|basket|checkout|wp-admin|wp-login"
                        r"|feed|rss|privacy|cookies?|terms|gdpr|oroi|en|de|fr|it|ru|es|bg|ro|tr|zh)(?=/|$|[.\-_])",
                        re.IGNORECASE)


def page_key(url):
    """The same page with or without https, www. or a trailing slash: one key."""
    return re.sub(r"^https?://(www\.)?", "", url).rstrip("/")


def inner_pages(links, home, domain, robots):
    """Up to INNER_PAGES inner pages: same website, no query, not the homepage, not boilerplate,
    allowed by robots.txt, shortest URLs first (sections of the site, not single articles)."""
    seen, pages = {page_key(home)}, []
    for link in sorted(links, key=lambda l: (len(l), l)):          # the URL itself breaks ties: the same order every run
        key = page_key(link)
        if (key in seen or "?" in link or domain_of(link) != domain
                or SKIP_PAGES.search(urlparse(link).path) or not robots.can_fetch(BOT_NAME, link)):
            continue
        seen.add(key)
        pages.append(link)
        if len(pages) == INNER_PAGES:
            break
    return pages


def save_pages(domain, pages):
    """All the pages of a website in one JSON file, written whole or not at all."""
    path = TEXTS_DIR / f"{domain}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"domain": domain, "pages": pages}, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)                      # atomic: the file is either the old one or the complete new one


def read_pages(domain):
    """The saved pages of a website (an empty list if it has none)."""
    path = TEXTS_DIR / f"{domain}.json"
    return json.loads(path.read_text(encoding="utf-8"))["pages"] if path.exists() else []


def visit(domain):
    """One full visit of a website, by one worker. Saves its pages, returns a record for the log."""
    get = make_get()                       # this visit's own pacing: at most 1 request per second
    status, url, html, robots = fetch_homepage(domain, get)
    pages = []
    saved = PART_A_TEXTS / f"{domain}.txt"
    if saved.exists():                     # reuse the homepage text our Part A crawler saved
        pages.append({"url": url, "source": "part A", "text": saved.read_text(encoding="utf-8")})

    if html is not None:
        soup = BeautifulSoup(html, PARSER)
        links = links_of(soup, url)        # links first: visible_text removes <script>/<style> from the soup
        if not pages:
            pages.append({"url": url, "source": "scraped", "text": visible_text(soup)})
        for page in inner_pages(links, url, domain, robots):
            try:
                r = get(page)
                if (r.status_code == 200 and "html" in r.headers.get("content-type", "").lower()
                        and domain_of(r.url) == domain):
                    pages.append({"url": r.url, "source": "scraped", "text": visible_text(decode(r))})
            except Exception:              # an inner page failing does not spoil the visit
                pass

    texts, kept = set(), []
    for p in pages:                        # no blank pages, and no page twice (e.g. two links to the same page)
        if p["text"] and p["text"] not in texts:
            texts.add(p["text"])
            kept.append(p)
    if kept:
        save_pages(domain, kept)
    return {"domain": domain, "status": status, "url": url, "pages": len(kept),
            "chars": sum(len(p["text"]) for p in kept), "reused": int(saved.exists()),
            "time": datetime.now().isoformat(timespec="seconds")}


def log_files():
    """Every log of the scrape: scrape_log.jsonl and the logs of the processes (scrape_log_0.jsonl, ...)."""
    return sorted(LOG_FILE.parent.glob(f"{LOG_FILE.stem}*.jsonl"))


def load_log():
    """Every visit so far, {domain: its latest record}. A half-written line (a crash) is skipped."""
    log = {}
    for path in log_files():
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                old = log.get(record["domain"])
                if old is None or record["time"] >= old["time"]:   # a retry replaces the earlier visit
                    log[record["domain"]] = record
    return log


def count_lines():
    """Lines in all the logs: the number of visits so far (for the progress line)."""
    total = 0
    for path in log_files():
        with open(path, "rb") as f:
            total += sum(chunk.count(b"\n") for chunk in iter(lambda: f.read(1 << 20), b""))
    return total


def run_visits(todo, log_path, workers, deadline, stop=lambda: False, report=True):
    """Visit the websites of `todo` with `workers` threads, writing one log line per visit to `log_path`.
    Stops when everything is done, at the deadline, when stop() becomes true, or on Ctrl+C
    (the visits in progress finish and are logged; Ctrl+C again stops at once)."""
    done, last = 0, time.time()
    pool, running, queue = ThreadPoolExecutor(workers), {}, iter(todo)
    out = open(log_path, "a", encoding="utf-8")

    def log_visit(future, domain):
        """Write the record of a finished visit to the log, on disk at once: a crash loses nothing."""
        try:
            record = future.result()
        except Exception as e:     # a bug or an odd page must not stop the whole scrape
            record = {"domain": domain, "status": f"error {type(e).__name__}", "url": "", "pages": 0,
                      "chars": 0, "reused": 0, "time": datetime.now().isoformat(timespec="seconds")}
        out.write(json.dumps(record, ensure_ascii=False) + "\n")
        out.flush()

    try:
        while True:
            while len(running) < workers and time.time() < deadline and not stop():
                domain = next(queue, None)
                if domain is None:
                    break
                running[pool.submit(visit, domain)] = domain
            if not running:
                break
            finished, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in finished:
                log_visit(future, running.pop(future))
                done += 1
                if report and done % 500 == 0:
                    now = time.time()
                    rate = 500 / (now - last) * 60     # websites per minute over the last 500
                    last = now
                    print(f"{datetime.now():%H:%M} visited {done:>7,} of {len(todo):,} | {rate:>4.0f} websites/min "
                          f"| ~{(len(todo) - done) / rate / 60:.1f} h left at this speed", flush=True)
    except KeyboardInterrupt:
        print("Interrupted: finishing the visits in progress (Ctrl+C again stops at once)...", flush=True)
        try:
            pool.shutdown(wait=True, cancel_futures=True)   # let the visits in progress finish (up to a minute)
        except KeyboardInterrupt:                           # interrupted again: stop waiting; the unfinished
            pass                                            # websites are not in the log, so the next run visits them
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
        for future, domain in running.items():   # visits that finished during the interrupt: logged too
            if future.done() and not future.cancelled():
                log_visit(future, domain)
                done += 1
        out.close()
    return done


def scrape_part(todo, log_path, workers, deadline, stop_event, texts_dir, part_a_texts):
    """One process of a parallel scrape: its share of the websites, its own log. Ctrl+C is left to the
    parent process, which tells every process to stop through stop_event."""
    global TEXTS_DIR, PART_A_TEXTS
    TEXTS_DIR, PART_A_TEXTS = texts_dir, part_a_texts       # the parent's paths (a new process re-reads the defaults)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    run_visits(todo, log_path, workers, deadline, stop=stop_event.is_set, report=False)


def scrape(domains, hours=None, max_domains=None, retry=(), workers=WORKERS, processes=PROCESSES):
    """Visit every website not yet in the logs, in a random order fixed by SEED. Resumes from the logs.
    retry: statuses to visit again (e.g. ("http 429",)); workers=1, processes=1 visits them one at a time.
    The websites are split among `processes` processes, each with workers // processes threads."""
    TEXTS_DIR.mkdir(parents=True, exist_ok=True)
    log = load_log()
    order = sorted(domains)
    random.Random(SEED).shuffle(order)     # the same random order on every run
    todo = [d for d in order if d not in log or log[d]["status"] in retry]
    if max_domains is not None:
        todo = todo[:max_domains]
    processes = max(1, min(processes, len(todo)))
    print(f"{len(log):,} websites already visited, {len(todo):,} to visit now "
          f"({processes} process{'es' if processes > 1 else ''}, {workers} websites at a time)", flush=True)
    deadline = time.time() + hours * 3600 if hours else float("inf")
    start = time.time()

    if processes == 1:
        done = run_visits(todo, LOG_FILE, workers, deadline)
    else:
        ctx = multiprocessing.get_context("spawn")           # a fresh process: safe from a notebook too
        stop = ctx.Event()
        parts = [ctx.Process(target=scrape_part, daemon=True,
                             args=(todo[i::processes], LOG_FILE.with_name(f"{LOG_FILE.stem}_{i}.jsonl"),
                                   max(1, workers // processes), deadline, stop, TEXTS_DIR, PART_A_TEXTS))
                 for i in range(processes)]
        before = count_lines()
        for part in parts:
            part.start()
        last_time, last_done = time.time(), 0
        try:
            while any(part.is_alive() for part in parts):
                for part in parts:
                    part.join(timeout=60 / processes)          # about one progress line a minute
                now, done = time.time(), count_lines() - before
                rate = (done - last_done) / (now - last_time) * 60
                last_time, last_done = now, done
                left = f"~{(len(todo) - done) / rate / 60:.1f} h left at this speed" if rate > 0 else ""
                print(f"{datetime.now():%H:%M} visited {done:>7,} of {len(todo):,} | {rate:>4.0f} websites/min | {left}",
                      flush=True)
        except KeyboardInterrupt:
            print("Interrupted: finishing the visits in progress (Ctrl+C again stops at once)...", flush=True)
            stop.set()                                         # every process stops starting new visits
            try:
                for part in parts:
                    part.join()                                # their visits in progress finish and are logged
            except KeyboardInterrupt:                          # interrupted again: stop at once; the unfinished
                for part in parts:                             # websites are not in the logs, so the next run visits them
                    part.terminate()
        done = count_lines() - before
    if time.time() > deadline:
        print("Time is up.")
    print(f"Done: {done:,} websites visited in this run, {(time.time() - start) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    import argparse

    import pandas as pd

    parser = argparse.ArgumentParser(description="Scrape the websites of data/domains_clean.csv (resumable).")
    parser.add_argument("--hours", type=float, help="stop after this many hours")
    parser.add_argument("--max-domains", type=int, help="visit at most this many websites")
    parser.add_argument("--retry", nargs="*", default=[], help='statuses to visit again, e.g. "http 429"')
    parser.add_argument("--workers", type=int, default=WORKERS, help="websites at the same time, in all processes")
    parser.add_argument("--processes", type=int, default=PROCESSES, help="processes the workers are split among")
    args = parser.parse_args()
    domains = pd.read_csv(DOMAINS_FILE, keep_default_na=False)["domain"]   # keep_default_na: a domain is never NaN
    scrape(domains, hours=args.hours, max_domains=args.max_domains, retry=tuple(args.retry),
           workers=args.workers, processes=args.processes)
