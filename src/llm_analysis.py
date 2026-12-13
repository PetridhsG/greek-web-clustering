"""
Step 5 - cluster analysis with an LLM.

For every cluster of the main clustering (Qwen3 k-means, k = 30) a local LLM (Qwen3-4B) reads the
cluster's most characteristic words and the opening text of sampled member websites, and writes a
name and a summary. Every prompt and every raw answer is saved in data/llm/, and finished clusters
are not asked again (resumable).

    from src.llm_analysis import load_clusters, cluster_profile, sample_members, load_texts, Namer
"""
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

REP_DIR = Path("data/representations")
CLU_DIR = Path("data/clustering")
OUT = Path("data/llm")
SEED = 2026
MODEL = "Qwen/Qwen3-4B"


# ----------------------------------------------------------------------------- data
def load_clusters(column="cluster_Qwen3"):
    """domain -> cluster of the chosen final clustering (Step 3)."""
    f = pd.read_csv(CLU_DIR / "final_clusters.csv", keep_default_na=False)
    return f[["domain", column]].rename(columns={column: "cluster"})


def top_words(labels, X_tfidf, vocab, n=15):
    """For each cluster: the words whose mean TF-IDF rises most in the cluster over the corpus."""
    overall = np.asarray(X_tfidf.mean(axis=0)).ravel()
    out = {}
    for c in np.unique(labels):
        if c < 0:
            continue
        lift = np.asarray(X_tfidf[np.where(labels == c)[0]].mean(axis=0)).ravel() - overall
        out[int(c)] = list(vocab[np.argsort(lift)[::-1][:n]])
    return out


def cluster_profile(clusters, features):
    """Size and simple statistics per cluster (features: site_features.parquet of Step 2)."""
    d = clusters.merge(features, on="domain", how="left")
    d["tld"] = d["domain"].str.extract(r"\.([^.]+)$")[0]
    g = d.groupby("cluster")
    prof = pd.DataFrame({
        "websites": g.size(),
        "share": g.size() / len(d),
        "median_words": g["words"].median(),
        "median_greek_share": g["greek_share"].median(),
        "share_.gr": g["tld"].apply(lambda s: (s == "gr").mean()),
        "share_.com": g["tld"].apply(lambda s: (s == "com").mean()),
    })
    return prof.sort_values("websites", ascending=False)


def sample_members(clusters, n=12, seed=SEED, draw=0):
    """n random member domains per cluster; draw 0, 1, ... are disjoint samples (for the stability check)."""
    rng = np.random.default_rng(seed)
    out = {}
    for c, g in clusters.groupby("cluster"):
        perm = rng.permutation(g["domain"].values)
        out[int(c)] = list(perm[draw * n:(draw + 1) * n])
    return out


def load_texts(domains, path="data/websites_full_text.csv.gz", max_chars=600):
    """The opening of the homepage (first page) of the given domains, read in pieces."""
    want, texts = set(domains), {}
    for chunk in pd.read_csv(path, usecols=["domain", "text"], dtype={"text": object},
                             keep_default_na=False, chunksize=20_000):
        chunk = chunk[chunk["domain"].isin(want)]
        for d, t in zip(chunk["domain"], chunk["text"]):
            home = t.split("\n\n", 1)[0]
            texts[d] = " ".join(home.split())[:max_chars]
    return texts


# ----------------------------------------------------------------------------- prompt
SYSTEM = ("You are a data analyst who studies the Greek web. You receive one cluster of Greek websites "
          "found by an unsupervised clustering algorithm, and you describe what the websites of the cluster "
          "have in common. Be specific and factual, base every statement on the evidence given, and do not "
          "invent details.")

TEMPLATE = """Cluster {cid} contains {size:,} websites ({share:.1%} of the {total:,} websites we clustered).

Most characteristic words of the cluster (TF-IDF, accents removed):
{words}

Opening text of the homepage of {k} randomly chosen websites of the cluster:
{examples}

Answer with a JSON object only, with these keys:
"name": a short English name for the cluster (2-5 words),
"name_el": the same name in Greek,
"summary": 2-3 sentences on what these websites are and what they offer,
"outliers": the domains above that do not fit the cluster (a list, possibly empty),
"confidence": "high", "medium" or "low", how clearly the evidence shows one common theme."""


def build_prompt(cid, size, total, words, examples):
    ex = "\n".join(f"- {d}: {t}" for d, t in examples)
    return TEMPLATE.format(cid=cid, size=size, share=size / total, total=total,
                           words=", ".join(words), k=len(examples), examples=ex)


def parse_json(text):
    """The first JSON object in the model's answer (tolerates text or code fences around it)."""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


# ----------------------------------------------------------------------------- model
class Namer:
    """Qwen3-4B on the GPU, deterministic (greedy) decoding, thinking mode off."""

    def __init__(self, model=MODEL, max_new_tokens=400):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model)
        self.llm = AutoModelForCausalLM.from_pretrained(model, dtype=torch.float16).to("cuda").eval()
        self.max_new_tokens = max_new_tokens

    def ask(self, prompt):
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
        text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        enc = self.tok(text, return_tensors="pt").to("cuda")
        with self.torch.inference_mode():
            out = self.llm.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False,
                                    pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    def close(self):
        del self.llm
        self.torch.cuda.empty_cache()


def run_naming(namer_factory, prompts, tag):
    """prompts: {cluster: prompt}. Answers are cached in data/llm/answers_<tag>.json (resumable)."""
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"answers_{tag}.json"
    done = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    todo = [c for c in prompts if str(c) not in done]
    namer = namer_factory() if todo else None
    for c in todo:
        t0 = time.time()
        raw = namer.ask(prompts[c])
        done[str(c)] = {"prompt": prompts[c], "raw": raw, "parsed": parse_json(raw)}
        path.write_text(json.dumps(done, ensure_ascii=False, indent=1), encoding="utf-8")
        name = (done[str(c)]["parsed"] or {}).get("name", "(unparsed)")
        print(f"[{tag}] cluster {c:>2}: {name}  ({time.time() - t0:.0f} s)", flush=True)
    if namer:
        namer.close()
    return {int(k): v for k, v in done.items()}
