"""
Step 1.2 - the dataframe of the websites, from the results of the scraper (src/scrape.py).

It is saved in three files with the same websites, in the same order:

    data/websites_short_text.csv.gz    the first 3,000 characters of every page
    data/websites_full_text.csv.gz     the full text of every page
    data/websites_no_text.parquet      without the text: its share of Greek and its first words

    from src.texts import load_websites
    domains = load_websites(domains)   # makes the files that are missing, then loads the one without the text
"""
import gzip
from pathlib import Path

import numpy as np
import pandas as pd

from src.scrape import TEXTS_DIR, load_log, read_pages

DATA_FILE = Path("data/websites_short_text.csv.gz")
FULL_FILE = Path("data/websites_full_text.csv.gz")
SMALL_FILE = Path("data/websites_no_text.parquet")
PAGE_CHARS = 3_000                   # characters kept per page in the short file


def outcome(status, n_pages):
    """What happened to a website, in a few words: did we get its text, and if not, why."""
    if n_pages > 0:
        return "text extracted"
    if status == "ok":
        return "no text (blank pages)"          # it answered, but its pages have no visible text (e.g. built by JavaScript)
    return {"not visited": "not visited", "down": "down (no answer)", "robots": "forbidden by robots.txt",
            "moved": "redirects to another website", "not html": "not an HTML page"}.get(
        status, "HTTP error" if status.startswith("http ") else "scraper error")


def build(websites):
    """Make the short and the full file from the scraped pages (data/texts) and the logs. Never overwrites a file."""
    log = pd.DataFrame(load_log().values(), columns=["domain", "status", "url", "pages"])
    scraped = log.loc[log["pages"] > 0, "domain"]
    if scraped.empty or not all((TEXTS_DIR / f"{d}.json").exists() for d in scraped):
        raise FileNotFoundError(f"{DATA_FILE} is missing and so are the scraped pages: download it from our shared Drive folder into data/")
    if FULL_FILE.exists():
        raise FileExistsError(f"{FULL_FILE} exists: move it away first")

    websites = websites[["domain", "lists"]].merge(log.drop(columns="pages"), on="domain", how="left", validate="one_to_one")
    websites = websites.fillna({"status": "not visited", "url": ""})
    parts = [f.with_suffix(".part") for f in (DATA_FILE, FULL_FILE)]         # renamed when complete: never half a file
    with gzip.open(parts[0], "wt", encoding="utf-8", newline="", compresslevel=4) as short, \
         gzip.open(parts[1], "wt", encoding="utf-8", newline="", compresslevel=5) as full:
        for start in range(0, len(websites), 5_000):                         # 5,000 at a time: the memory stays low
            piece = websites.iloc[start:start + 5_000].copy()
            pages = [[p["text"] for p in read_pages(d)] for d in piece["domain"]]
            piece["outcome"] = [outcome(s, len(p)) for s, p in zip(piece["status"], pages)]
            piece["pages"] = [len(p) for p in pages]
            piece["chars"] = [sum(map(len, p)) for p in pages]
            piece["words"] = [sum(len(t.split()) for t in p) for p in pages]
            piece["text"] = ["\n\n".join(t[:PAGE_CHARS] for t in p) for p in pages]
            piece.to_csv(short, index=False, header=start == 0)
            piece["text"] = ["\n\n".join(" ".join(t.split()) for t in p) for p in pages]      # a blank line only between pages
            piece.to_csv(full, index=False, header=start == 0)
    for part, f in zip(parts, (DATA_FILE, FULL_FILE)):
        part.replace(f)


def greek_share(text):
    """The share of Greek letters among the Greek and Latin letters of a text (0 if it has none)."""
    c = np.frombuffer(text.encode("utf-16-le"), dtype=np.uint16)          # numbers, not letters: much faster to count
    greek = (((c >= 0x370) & (c <= 0x3FF)) | ((c >= 0x1F00) & (c <= 0x1FFF))).sum()
    latin = (((c >= ord("a")) & (c <= ord("z"))) | ((c >= ord("A")) & (c <= ord("Z")))).sum()
    return greek / (greek + latin) if greek + latin else 0.0


def read_short():
    """The short file, 10,000 websites at a time: all the texts together need about 5 GB of memory."""
    return pd.read_csv(DATA_FILE, dtype={"text": object}, keep_default_na=False, chunksize=10_000)


def without_text(piece):
    """Replace the text with the two things the EDA needs from it: its share of Greek and its first words."""
    assert piece.loc[piece["pages"] > 0, "text"].str.strip().ne("").all(), "a website with pages but an empty text"
    return piece.assign(greek=piece["text"].map(greek_share),
                        text_start=piece["text"].map(lambda t: " ".join(t[:600].split()))).drop(columns="text")


def load_websites(websites):
    """The dataframe of the websites without their texts. Makes the files the first time (or when the texts are newer)."""
    if not DATA_FILE.exists():
        build(websites)
    if not SMALL_FILE.exists() or SMALL_FILE.stat().st_mtime < DATA_FILE.stat().st_mtime:
        small = pd.concat(map(without_text, read_short()), ignore_index=True)
        small.to_parquet(SMALL_FILE.with_suffix(".part"), index=False)
        SMALL_FILE.with_suffix(".part").replace(SMALL_FILE)
    loaded = pd.read_parquet(SMALL_FILE)
    assert loaded["domain"].tolist() == websites["domain"].tolist(), f"{SMALL_FILE} is not from this list of websites"
    return loaded


if __name__ == "__main__":           # a small check: python -m src.texts
    assert greek_share("Καλημέρα ΕΛΛΆΔΑ 123") == 1 and greek_share("hello") == 0 and greek_share("αβ ab") == 0.5
