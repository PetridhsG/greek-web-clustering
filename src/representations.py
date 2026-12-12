"""
Step 2 - which websites we cluster, and their representations (TF-IDF, e5, Qwen3).

Starts from the `sites` dataframe of the main notebook (columns: domain, pages, chars, text;
text = the pages joined by a blank line, homepage first). Everything is saved in
data/representations/ and loaded from there when it exists, so each piece is computed once.

    from src.representations import select_sites, tfidf, e5, qwen
    clean, funnel = select_sites(sites)          # the websites we cluster (frozen once saved)
    X_tfidf, vocab, X_lsa = tfidf(clean)
    X_e5 = e5(clean)                             # GPU, ~40 min the first time
    X_qwen = qwen(clean)                         # GPU, ~1.5 h the first time (bonus)
"""
import time
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import regex

REP_DIR = Path("data/representations")
CLUSTERED = REP_DIR / "clustered_domains.csv"     # the frozen list of websites we cluster, in order
SEED = 2026


# --------------------------------------------------------------------------- 2.1 which websites
WORD = regex.compile(r"\p{L}+")
GREEK_WORD = regex.compile(r"(?<!\p{L})[\u0370-\u03FF\u1F00-\u1FFF]+(?!\p{L})")   # a whole word of Greek letters only


def word_counts(text):
    """(words, Greek words) of a text, with the Part A rule: a word is a run of letters, and it is
    Greek if all its letters are in U+0370-03FF or U+1F00-1FFF. Two regex scans, no Python loop."""
    if not isinstance(text, str):
        return 0, 0
    return len(WORD.findall(text)), len(GREEK_WORD.findall(text))


def greek_share(text):
    """Share of Greek words in a text (Part A rule); NaN for a text without words."""
    n, g = word_counts(text)
    return g / n if n else np.nan


MIN_WORDS = 30                 # fewer words: loaders, "under construction", JavaScript-only pages
TEMPLATE_MIN_SITES = 10        # a text start shared by at least this many websites ...
TEMPLATE_MAX_WORDS = 400       # ... whose median length is below this: a placeholder, not content
MIN_GREEK_ALL, MIN_GREEK_HOME = 0.30, 0.50
FOR_SALE_MAX_WORDS = 400       # longer texts have real content next to the "for sale" notice
FOR_SALE = (r"πωλείται το domain|domain πωλείται|domain [^ ]+ πωλείται|domain (?:[^ ]+ )?είναι προς πώληση|"
            r"domain name\)?,? είναι διαθέσιμο προς πώληση|domain (?:name )?(?:[^ ]+ )?is for sale|domain for sale|buy this domain")
PREV_LIST = REP_DIR / "clustered_domains_prev.csv"   # the list before the last change of rules (to re-index vectors)


def select_sites(sites):
    """The websites we cluster, and a table of how many each rule removes.
    Once saved, the list is frozen: later calls return the same websites in the same order."""
    REP_DIR.mkdir(parents=True, exist_ok=True)
    c = sites.copy()
    feats = REP_DIR / "site_features.parquet"            # word counts are slow on full texts: computed once
    if feats.exists() and len(f := pd.read_parquet(feats)) == len(c) and (f["domain"].values == c["domain"].values).all():
        c[["words", "greek_share", "greek_share_home"]] = f[["words", "greek_share", "greek_share_home"]].values
    else:
        t0 = time.time()
        wc = np.array([word_counts(t) for t in c["text"]])
        hc = np.array([word_counts(t.split("\n\n", 1)[0]) for t in c["text"]])
        c["words"] = wc[:, 0]
        with np.errstate(invalid="ignore", divide="ignore"):
            c["greek_share"] = np.where(wc[:, 0] > 0, wc[:, 1] / np.maximum(wc[:, 0], 1), np.nan)
            c["greek_share_home"] = np.where(hc[:, 0] > 0, hc[:, 1] / np.maximum(hc[:, 0], 1), np.nan)
        c[["domain", "words", "greek_share", "greek_share_home"]].to_parquet(feats, index=False)
        print(f"Word counts and Greek shares computed ({(time.time() - t0) / 60:.1f} min), saved to {feats}")
    key = c["text"].str.slice(0, 300)
    grp = c.groupby(key)["words"].agg(group_size="size", group_words="median")
    c = c.join(grp, on=key)

    rules = {
        f"near-empty (< {MIN_WORDS} words)": c["words"] < MIN_WORDS,
        "placeholder template": (c["group_size"] >= TEMPLATE_MIN_SITES) & (c["group_words"] < TEMPLATE_MAX_WORDS),
        "non-Greek": (c["greek_share"] < MIN_GREEK_ALL) & ~(c["greek_share_home"] >= MIN_GREEK_HOME),
        "domain for sale": (c["text"].str.slice(0, 400).str.lower().str.contains(FOR_SALE, regex=True)
                            & (c["words"] < FOR_SALE_MAX_WORDS)),
    }
    keep = pd.Series(True, index=c.index)
    funnel = [("websites with text", len(c))]
    for name, mask in rules.items():
        keep &= ~mask
        funnel.append((f"after removing {name}", int(keep.sum())))
    funnel = pd.DataFrame(funnel, columns=["step", "websites"])
    funnel["removed"] = (-funnel["websites"].diff()).fillna(0).astype(int)
    funnel["share of websites with text"] = (funnel["websites"] / len(c)).map("{:.1%}".format)

    clean = c[keep].reset_index(drop=True)
    if CLUSTERED.exists():
        saved = pd.read_csv(CLUSTERED, keep_default_na=False)["domain"]
        if len(saved) == len(clean) and (saved.values == clean["domain"].values).all():
            print(f"The list of {len(clean):,} websites is unchanged ({CLUSTERED})")
        else:                                               # the rules changed: keep the old list to re-index vectors
            CLUSTERED.replace(PREV_LIST)
            clean[["domain"]].to_csv(CLUSTERED, index=False)
            print(f"The rules changed the list: {len(saved):,} -> {len(clean):,} websites. "
                  f"Saved {CLUSTERED}; the previous list is in {PREV_LIST}")
    else:
        clean[["domain"]].to_csv(CLUSTERED, index=False)
        print(f"Saved the list of {len(clean):,} websites we cluster to {CLUSTERED}")
    clean = clean.drop(columns=["group_size", "group_words"])
    return clean, funnel


def reuse_rows(path, clean):
    """A vector file computed for the previous list: keep the rows of the websites that stay, in the
    new order (each website's vector does not depend on the others, so nothing is recomputed).
    Returns the array, or None if the file cannot be reused."""
    if not path.exists():
        return None
    X = np.load(path)                                   # fully in memory: Windows cannot overwrite a mapped file
    if X.shape[0] == len(clean):
        return X
    if PREV_LIST.exists():
        prev = pd.read_csv(PREV_LIST, keep_default_na=False)["domain"]
        if len(prev) == X.shape[0]:
            pos = pd.Series(np.arange(len(prev)), index=prev.values)
            missing = ~clean["domain"].isin(pos.index)
            assert not missing.any(), f"{missing.sum()} websites are new: they need to be computed"
            Y = np.ascontiguousarray(X[pos.loc[clean["domain"]].values])
            del X
            tmp = path.with_name(path.stem + "_new.npy")
            np.save(tmp, Y)
            tmp.replace(path)                               # replace only once the new file is complete
            import shutil                                   # the saved page shards belong to the old list
            shutil.rmtree(path.parent / {"e5_large.npy": "e5_shards", "qwen3_4b.npy": "qwen_shards"}.get(path.name, "-"),
                          ignore_errors=True)
            print(f"Re-indexed {path.name}: kept {len(Y):,} of {len(prev):,} rows (no recomputation)")
            return Y
    return None


# --------------------------------------------------------------------------- 2.2 TF-IDF
def strip_accents(s):
    """Lowercase, remove Greek (and other) accents, final sigma -> sigma."""
    s = unicodedata.normalize("NFD", s.lower())
    return "".join(ch for ch in s if unicodedata.category(ch) != "Mn").replace("ς", "σ")


GREEK_STOP = """
αλλα αν αντι απο αυτα αυτεσ αυτη αυτο αυτοι αυτοσ αυτουσ αυτων για δε δεν εαν ειμαι ειναι εισαι ειστε εκεινα
εκεινη εκεινο εκεινοι εκεινοσ εμεισ εναν ενα ενασ ενω επι η θα ισωσ κ και κατα κι μα με μετα μη μην μια μιασ
μονο μου να ναι ο οι ομωσ οπωσ οσο οτι παρα ποια ποιο ποιοσ που προσ πωσ σε σασ στα στη στην στο στον στουσ
στισ στων τα τη την τησ τι τιποτα τισ το τοι τον τοτε του τουσ των ωσ οπου εδω εκει πολυ πιο ολα ολουσ ολεσ
ολη ολο ολοι εχει εχουν εχουμε εχετε ηταν ηδη ακομα ακομη επισησ οποια οποιο οποιοσ οποιεσ οποιων οποιουσ
μασ εσεισ εγω εσυ καθε κατι καποιο καποια λιγο μεσα εξω πανω κατω πριν τωρα παντα σου σασ μπορειτε
εμασ ειμαστε πρεπει οταν
""".split()
WEB_STOP = """
cookies cookie menu home contact login search cart account privacy policy terms copyright rights reserved
facebook instagram twitter youtube linkedin email mail tel fax newsletter skip content navigation toggle info com www
αρχικη επικοινωνια μενου αναζητηση καλαθι συνδεση εγγραφη λογαριασμοσ πολιτικη απορρητου ορουσ χρησησ
περισσοτερα διαβαστε συνεχεια αποδοχη ρυθμισεισ μεταβαση περιεχομενο σελιδα
οροι τηλ βρειτε javascript browser
""".split()


def tfidf(clean, max_features=100_000, min_df=5, max_df=0.40, lsa_dims=300):
    """TF-IDF (accents removed, stop words and web boilerplate removed, sublinear tf) and a
    300-d LSA projection for clustering. Returns (X_tfidf, vocab, X_lsa)."""
    import joblib
    import scipy.sparse as sp
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
    from sklearn.preprocessing import normalize

    f_x, f_vocab, f_lsa = REP_DIR / "tfidf.npz", REP_DIR / "tfidf_vocab.joblib", REP_DIR / "tfidf_lsa300.npy"
    if f_x.exists() and f_lsa.exists() and np.load(f_lsa, mmap_mode="r").shape[0] == len(clean):
        print("Loaded TF-IDF from", REP_DIR)
        return sp.load_npz(f_x), joblib.load(f_vocab), np.load(f_lsa)
    stop = {strip_accents(w) for w in GREEK_STOP + WEB_STOP} | {strip_accents(w) for w in ENGLISH_STOP_WORDS}
    vec = TfidfVectorizer(preprocessor=strip_accents, token_pattern=r"(?u)\b[^\W\d_]{3,}\b",
                          stop_words=sorted(stop), min_df=min_df, max_df=max_df,
                          max_features=max_features, sublinear_tf=True, dtype=np.float32)
    t0 = time.time()
    X = vec.fit_transform(clean["text"])
    vocab = vec.get_feature_names_out()
    svd = TruncatedSVD(n_components=min(lsa_dims, X.shape[1] - 1), random_state=SEED)
    X_lsa = normalize(svd.fit_transform(X)).astype(np.float32)
    sp.save_npz(f_x, X); joblib.dump(vocab, f_vocab); np.save(f_lsa, X_lsa)
    print(f"TF-IDF: {X.shape[0]:,} websites x {X.shape[1]:,} words, {X.nnz / X.shape[0]:.0f} words per website; "
          f"LSA({X_lsa.shape[1]}) keeps {svd.explained_variance_ratio_.sum():.1%} of the variance "
          f"({(time.time() - t0) / 60:.1f} min)")
    return X, vocab, X_lsa


# --------------------------------------------------------------------------- 2.3 e5
E5_MODEL = "intfloat/multilingual-e5-large"


def page_chunks(clean, words_per_page, max_pages):
    """One chunk per page (the first words of each page), and the row each chunk belongs to."""
    chunks, owner = [], []
    for i, text in enumerate(clean["text"]):
        for p in [p for p in text.split("\n\n") if p.strip()][:max_pages]:
            chunks.append(" ".join(p.split()[:words_per_page]))
            owner.append(i)
    return chunks, np.asarray(owner)


def e5(clean, words_per_page=256, max_pages=6, shard=50_000, batch_size=128):
    """multilingual-e5-large: one vector per page (first 256 words, 'passage: ' prefix),
    mean over the pages of a website, L2-normalised. Returns an array (websites x 1024)."""
    from sklearn.preprocessing import normalize
    path = REP_DIR / "e5_large.npy"
    X = reuse_rows(path, clean)
    if X is not None:
        print("Loaded e5 from", path)
        return X
    import torch
    from sentence_transformers import SentenceTransformer
    shards = REP_DIR / "e5_shards"; shards.mkdir(exist_ok=True)
    chunks, owner = page_chunks(clean, words_per_page, max_pages)
    print(f"{len(chunks):,} pages for {len(clean):,} websites ({len(chunks) / len(clean):.1f} per website)")
    model = SentenceTransformer(E5_MODEL, device="cuda" if torch.cuda.is_available() else "cpu")
    model.max_seq_length = 512
    if torch.cuda.is_available():
        model.half()
    n_shards = (len(chunks) + shard - 1) // shard
    for k in range(n_shards):
        f = shards / f"shard_{k:03d}.npy"
        if f.exists():
            continue
        emb = model.encode(["passage: " + c for c in chunks[k * shard:(k + 1) * shard]], batch_size=batch_size,
                           normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=True)
        np.save(f, emb.astype(np.float32))
        print(f"saved {f.name} ({min((k + 1) * shard, len(chunks)):,}/{len(chunks):,})", flush=True)
    page_emb = np.concatenate([np.load(shards / f"shard_{k:03d}.npy") for k in range(n_shards)])
    X = np.zeros((len(clean), page_emb.shape[1]), dtype=np.float32)
    np.add.at(X, owner, page_emb)
    X = normalize(X).astype(np.float32)
    np.save(path, X)
    print("Saved", path, X.shape)
    return X


# --------------------------------------------------------------------------- 2.5 Qwen3 (bonus)
QWEN_MODEL = "Qwen/Qwen3-4B"
PROMPT_HEAD, PROMPT_TAIL = 'Website text: "', '"\nIn one word, this website is about: "'


def qwen(clean, words_per_page=60, max_tokens=256, batch_size=32, shard=20_000):
    """Prompt-based last-token embedding from Qwen3-4B (PromptEOL): the hidden state of the last
    token of 'Website text: "<text>"\\nIn one word, this website is about: "', L2-normalised."""
    path = REP_DIR / "qwen3_4b.npy"
    X = reuse_rows(path, clean)
    if X is not None:
        print("Loaded Qwen3 from", path)
        return X
    import torch
    from transformers import AutoModel, AutoTokenizer
    shards = REP_DIR / "qwen_shards"; shards.mkdir(exist_ok=True)
    tok = AutoTokenizer.from_pretrained(QWEN_MODEL)
    tok.padding_side = "left"                       # the last position is the last real token
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    llm = AutoModel.from_pretrained(QWEN_MODEL, dtype=torch.float16).to("cuda").eval()

    def short(text):
        pages = [p for p in text.split("\n\n") if p.strip()][:6]
        return " ".join(" ".join(p.split()[:words_per_page]) for p in pages)

    n = len(clean)
    n_shards = (n + shard - 1) // shard
    for k in range(n_shards):
        f = shards / f"shard_{k:03d}.npy"
        if f.exists():
            continue
        texts = clean["text"].iloc[k * shard:(k + 1) * shard].map(short).tolist()
        ids = tok(texts, add_special_tokens=False, truncation=True, max_length=max_tokens)["input_ids"]
        prompts = [PROMPT_HEAD + tok.decode(i) + PROMPT_TAIL for i in ids]
        order = np.argsort([len(p) for p in prompts])    # similar lengths together: less padding
        out = np.zeros((len(prompts), llm.config.hidden_size), dtype=np.float32)
        t0 = time.time()
        with torch.inference_mode():
            for b in range(0, len(order), batch_size):
                idx = order[b:b + batch_size]
                enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to("cuda")
                h = llm(**enc).last_hidden_state[:, -1, :]
                out[idx] = torch.nn.functional.normalize(h.float(), dim=-1).cpu().numpy()
        np.save(f, out)
        print(f"saved {f.name} ({min((k + 1) * shard, n):,}/{n:,}) in {(time.time() - t0) / 60:.1f} min", flush=True)
    X = np.concatenate([np.load(shards / f"shard_{k:03d}.npy") for k in range(n_shards)])
    np.save(path, X)
    del llm
    torch.cuda.empty_cache()
    print("Saved", path, X.shape)
    return X


# --------------------------------------------------------------------------- 2.4 sanity checks
def neighbours(X, domains, idx, k=5):
    """The k nearest websites (cosine) of each website in idx: [[(domain, similarity), ...], ...]."""
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=k + 1, metric="cosine").fit(X)
    dist, ind = nn.kneighbors(X[idx])
    return [[(domains[j], 1 - d) for j, d in zip(r[1:], dr[1:])] for r, dr in zip(ind, dist)]


def knn_overlap(XA, XB, sample, k=10):
    """For each website in sample: the share of its k nearest neighbours that XA and XB have in common."""
    from sklearn.neighbors import NearestNeighbors
    sets = []
    for X in (XA, XB):
        nn = NearestNeighbors(n_neighbors=k + 1, metric="cosine").fit(X)
        sets.append([set(r[1:]) for r in nn.kneighbors(X[sample], return_distance=False)])
    return np.array([len(a & b) / k for a, b in zip(*sets)])
