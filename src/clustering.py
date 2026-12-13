"""
Step 3 - clustering benchmark on the representations of Step 2.

Every run (representation x algorithm x setting) is cached in data/clustering/ as its labels, and its
metrics are appended to data/clustering/results.csv, so the benchmark can be stopped and resumed.

    from src.clustering import Benchmark
    bench = Benchmark(vectors)           # {"TF-IDF": ..., "e5": ..., "Qwen3": ...}, vectors of length 1 (Step 2)
    bench.run_all()                      # hours the first time, seconds afterwards
"""
import json
import re
import time
from itertools import combinations
import warnings
warnings.filterwarnings("ignore", message="n_jobs value")   # UMAP: a fixed seed means one thread
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import normalize

REP_DIR = Path("data/representations")
OUT = Path("data/clustering")
SEED = 2026

K_GRID = [5, 8, 10, 12, 15, 20, 25, 30, 40, 50]          # k-means and Ward
GMM_GRID = [8, 12, 16, 20, 25, 30, 40]                  # Gaussian mixture components
HDB_GRID = [(m, s) for m in [100, 250, 500, 1000, 2000] for s in [10, 50]]   # (min_cluster_size, min_samples)
EVAL_SIZE = 12_000                                      # evaluation sample (also the Ward sample)


def load_representations(with_qwen=True):
    """The L2-normalised representations, in the order of clustered_domains.csv."""
    domains = pd.read_csv(REP_DIR / "clustered_domains.csv", keep_default_na=False)["domain"].values
    files = {"TF-IDF": "tfidf_lsa300.npy", "e5": "e5_large.npy", "Qwen3": "qwen3_4b.npy"}
    reps = {}
    for name, f in files.items():
        if name == "Qwen3" and (not with_qwen or not (REP_DIR / f).exists()):
            continue
        X = np.load(REP_DIR / f)
        assert len(X) == len(domains), f"{f}: {len(X)} rows, expected {len(domains)}"
        reps[name] = normalize(X).astype(np.float32)
    return reps, domains


def hdbscan_factory():
    """The fastest HDBSCAN available."""
    try:
        from hdbscan import HDBSCAN
        return "hdbscan", lambda m, s: HDBSCAN(min_cluster_size=m, min_samples=s,
                                               cluster_selection_method="eom", core_dist_n_jobs=-1)
    except ImportError:
        pass
    try:
        from fast_hdbscan import HDBSCAN
        return "fast_hdbscan", lambda m, s: HDBSCAN(min_cluster_size=m, min_samples=s, cluster_selection_method="eom")
    except ImportError:
        from sklearn.cluster import HDBSCAN
        return "scikit-learn (slow)", lambda m, s: HDBSCAN(min_cluster_size=m, min_samples=s,
                                                           cluster_selection_method="eom")


def size_entropy(labels):
    """How evenly the websites are spread over the clusters, in [0, 1] (1 = all clusters equal)."""
    lab = labels[labels >= 0]
    if len(lab) == 0:
        return 0.0
    p = np.bincount(lab) / len(lab)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum() / np.log(len(p))) if len(p) > 1 else 0.0


class Benchmark:
    def __init__(self, reps):
        OUT.mkdir(parents=True, exist_ok=True)
        self.reps = reps
        self.n = len(next(iter(reps.values())))
        self.eval = np.sort(np.random.default_rng(SEED).choice(self.n, min(EVAL_SIZE, self.n), replace=False))
        self.results_file = OUT / "results.csv"
        self.results = pd.read_csv(self.results_file).to_dict("records") if self.results_file.exists() else []
        self.done = {(r["rep"], r["algorithm"], r["params"]) for r in self.results}
        self.hdb_name, self.hdb = hdbscan_factory()
        self.ward_trees = {}
        self._u10 = {}

    # ----------------------------------------------------------------- projections
    def umap(self, rep, dim):
        """UMAP projection (cosine, 30 neighbours, min_dist 0), cached on disk."""
        path = OUT / f"umap{dim}_{rep}.npy"
        if path.exists():
            return np.load(path)
        import umap
        t0 = time.time()
        U = umap.UMAP(n_components=dim, n_neighbors=30, min_dist=0.0, metric="cosine",
                      random_state=SEED, low_memory=True).fit_transform(self.reps[rep]).astype(np.float32)
        np.save(path, U)
        print(f"UMAP {dim}-d for {rep}: {(time.time() - t0) / 60:.1f} min", flush=True)
        return U

    def umap2d_sample(self, rep, idx):
        """2-d UMAP for plots, fitted only on the plotted websites (a 30k sample: 6x faster than all)."""
        path = OUT / f"umap2_sample{len(idx)}_{rep}.npy"
        if path.exists():
            return np.load(path)
        import umap
        P = umap.UMAP(n_components=2, n_neighbors=30, min_dist=0.1, metric="cosine",
                      random_state=SEED).fit_transform(self.reps[rep][idx]).astype(np.float32)
        np.save(path, P)
        return P

    def u10(self, rep):
        if rep not in self._u10:
            self._u10[rep] = self.umap(rep, 10)
        return self._u10[rep]

    # ----------------------------------------------------------------- metrics
    def evaluate(self, rep, labels):
        X, lab = self.reps[rep][self.eval], labels[self.eval]
        ok = lab >= 0                                   # HDBSCAN noise is left out of the metrics
        out = {"k": int(len(np.unique(labels[labels >= 0]))), "noise_share": float((labels < 0).mean()),
               "size_entropy": size_entropy(labels)}
        if len(np.unique(lab[ok])) < 2:
            return {**out, "silhouette": np.nan, "davies_bouldin": np.nan, "calinski_harabasz": np.nan}
        return {**out,
                "silhouette": float(silhouette_score(X[ok], lab[ok], metric="cosine")),
                "davies_bouldin": float(davies_bouldin_score(X[ok], lab[ok])),
                "calinski_harabasz": float(calinski_harabasz_score(X[ok], lab[ok]))}

    # ----------------------------------------------------------------- one run
    @staticmethod
    def label_file(rep, algo, params):
        return OUT / f"{rep}__{algo}__{'_'.join(f'{k}{v}' for k, v in sorted(params.items()))}.npy"

    def run(self, rep, algo, params, fit):
        key = (rep, algo, json.dumps(params, sort_keys=True))
        path = self.label_file(rep, algo, params)
        if path.exists():
            labels = np.load(path)
        else:
            t0 = time.time()
            labels = np.asarray(fit(), dtype=np.int32)
            np.save(path, labels)
            print(f"{rep:6s} {algo:8s} {params}  ({time.time() - t0:.0f} s)", flush=True)
        if key not in self.done:
            self.results.append({"rep": rep, "algorithm": algo, "params": key[2], **params,
                                 **self.evaluate(rep, labels)})
            self.done.add(key)
            pd.DataFrame(self.results).to_csv(self.results_file, index=False)
        return labels

    # ----------------------------------------------------------------- algorithms
    def kmeans(self, rep, k, seed=SEED):
        return KMeans(k, n_init=3, random_state=seed).fit_predict(self.reps[rep])

    def stability(self, rep, k, seeds=(SEED + 1, SEED + 2)):
        """Mean adjusted Rand index between k-means runs that differ only in their random start (1 = always the
        same clusters). The extra runs are saved like the others, but they are not part of the results table."""
        runs = [self.labels(rep, "kmeans", {"k": k})]
        for seed in seeds:
            path = self.label_file(rep, "kmeans", {"k": k, "seed": seed})
            if not path.exists():
                np.save(path, self.kmeans(rep, k, seed).astype(np.int32))
            runs.append(np.load(path))
        return float(np.mean([adjusted_rand_score(a, b) for a, b in combinations(runs, 2)]))

    def ward(self, rep, k):
        """Ward tree built once on the evaluation sample, cut at k clusters; the other websites
        get the label of the nearest cluster centre (cosine)."""
        from scipy.cluster.hierarchy import fcluster, ward
        X = self.reps[rep]
        if rep not in self.ward_trees:
            self.ward_trees[rep] = ward(X[self.eval].astype(np.float64))
        lab_s = fcluster(self.ward_trees[rep], k, criterion="maxclust") - 1
        cent = normalize(np.vstack([X[self.eval][lab_s == c].mean(0) for c in range(lab_s.max() + 1)]))
        labels = np.empty(self.n, dtype=np.int32)
        for s in range(0, self.n, 50_000):
            labels[s:s + 50_000] = np.argmax(X[s:s + 50_000] @ cent.T, axis=1)
        labels[self.eval] = lab_s
        return labels

    def gmm(self, rep, k):
        """Full-covariance mixture on the 10-d UMAP space. UMAP (min_dist=0) stacks identical texts on one
        point, which can give a component zero variance; a small regularisation of the covariances
        (reg_covar, raised only if needed) and float64 avoid that."""
        U = self.u10(rep).astype(np.float64)
        for reg in (1e-4, 1e-3, 1e-2):
            try:
                return GaussianMixture(k, covariance_type="full", n_init=2, reg_covar=reg,
                                       random_state=SEED).fit(U).predict(U)
            except ValueError:
                print(f"  GMM k={k} on {rep}: ill-defined covariance with reg_covar={reg}, retrying", flush=True)
        raise RuntimeError(f"GMM k={k} on {rep} failed")

    def hdbscan(self, rep, m, s):
        return self.hdb(m, s).fit_predict(self.u10(rep))

    def run_all(self):
        warnings.filterwarnings("ignore", category=FutureWarning)
        print("HDBSCAN implementation:", self.hdb_name)
        for rep in self.reps:
            for k in K_GRID:
                self.run(rep, "kmeans", {"k": k}, lambda: self.kmeans(rep, k))
            for k in K_GRID:
                self.run(rep, "ward", {"k": k}, lambda: self.ward(rep, k))
            for k in GMM_GRID:
                self.run(rep, "gmm", {"k": k}, lambda: self.gmm(rep, k))
            for m, s in HDB_GRID:
                self.run(rep, "hdbscan", {"min_cluster_size": m, "min_samples": s}, lambda: self.hdbscan(rep, m, s))
        return self.table()

    def table(self):
        return pd.DataFrame(self.results)

    def labels(self, rep, algo, params):
        if isinstance(params, str):
            params = json.loads(params)
        return np.load(self.label_file(rep, algo, params))


def describe(labels, X_tfidf, vocab, domains, n_words=8, n_examples=6, seed=SEED):
    """One row per cluster: size, the words whose mean TF-IDF rises most in the cluster, random members."""
    rng = np.random.default_rng(seed)
    overall = np.asarray(X_tfidf.mean(axis=0)).ravel()
    rows = []
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        lift = np.asarray(X_tfidf[idx].mean(axis=0)).ravel() - overall
        rows.append({"cluster": "noise" if c < 0 else int(c), "websites": len(idx),
                     "share": f"{len(idx) / len(labels):.1%}",
                     "top words": ", ".join(re.sub("σ$", "ς", w) for w in vocab[np.argsort(lift)[::-1][:n_words]]),
                     "examples": ", ".join(domains[rng.choice(idx, min(n_examples, len(idx)), replace=False)])})
    return pd.DataFrame(rows).sort_values("websites", ascending=False).reset_index(drop=True)
