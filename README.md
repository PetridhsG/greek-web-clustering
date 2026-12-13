# Clustering the Greek Web

Assignment II, Part B · Practical Data Science, MSc in Data Science, Athens University of Economics and Business (AUEB)

**Team:** Giannis Petridis, Alexander Iatropoulos

What is the Greek web about? We merge the lists of Greek websites that all the teams found in Part A, get the text of
every website, cluster them, and describe the clusters. **The report is one notebook:
[`clustering_greek_web.ipynb`](clustering_greek_web.ipynb).** It is saved with all its outputs, so you can read it
without running anything.

## What we found

- **214,391 websites** in the merged list. We visited all of them and have the text of 183,509 (85.6%). After removing
  empty, for-sale and non-Greek pages, we cluster **175,574**.
- **Main clustering:** Qwen3 vectors, k-means, **30 topics**, chosen from 111 clusterings.
- **The Greek web is mostly small businesses and professionals:** shops, doctors, builders, food producers, hotels.
  The largest single topic is online gambling (6.4%).
- **The closest match to our own labels** (200 websites) is e5 with k-means and 10 clusters: adjusted Rand index 0.62.

## The steps

| Step | What it does | Code |
|---|---|---|
| 0 | the shared lists of domains | `data/domains/` |
| 1 | merge and clean the domains, get the texts, explore the data | `src/scrape.py`, `src/texts.py` |
| 2 | three representations: TF-IDF, e5, Qwen3 | `src/representations.py` |
| 3 | k-means, Ward, Gaussian mixture and HDBSCAN, with many settings | `src/clustering.py` |
| 4 | 200 websites labelled by both of us, agreement, comparison with the clusters | `src/annotate.py`, `src/annotate_claude.py` |
| 5 | an LLM (Qwen3-4B) names and summarises the clusters, and we correct it | `src/llm_analysis.py` |

## The data

| In this repository | What it is |
|---|---|
| `data/domains/` | the list of every team, as uploaded |
| `data/domains_clean.csv` | the merged list, one row per website |
| `data/annotation/` | the 200 websites, the labels of each annotator, the resolved disagreements, the ground truth |
| `data/llm/` | the prompts and answers of the LLM, and our final names and summaries |

The large files are not in this repository. They are in our **[Google Drive folder](https://drive.google.com/drive/folders/1GF9lA3DUDviOYt5UKqDVM7jxylNJLht4?usp=sharing)**, together with all the
files above:

| Only in the Drive folder | Size | Made by |
|---|---|---|
| `data/websites_short_text.csv.gz`, `data/websites_full_text.csv.gz`, `data/websites_no_text.parquet` | 2.1 GB | `python -m src.scrape`, then section 1.2 of the notebook |
| `data/representations/` | 3.1 GB | section 2.1 of the notebook, then `RUN_REPRESENTATIONS = True` |
| `data/clustering/` | 105 MB | `RUN_CLUSTERING = True` |

## How to run it

**1. Get the data.** Download the `data` folder from our
[Google Drive folder](https://drive.google.com/drive/folders/1GF9lA3DUDviOYt5UKqDVM7jxylNJLht4?usp=sharing) (about 5 GB)
and put it in the root directory of the project, next to the notebook, in place of the `data` folder of this repository.
If it is a zip file, extract it there first.

**2. Install the packages**, with Python 3.12:

```
pip install pandas pyarrow numpy scipy scikit-learn matplotlib jinja2 joblib requests beautifulsoup4 lxml tldextract regex ipykernel
```

**3. Open the notebook and choose "Run All".** It takes about 2 minutes and needs less than 6 GB of memory. The notebook
loads the saved results and repeats none of the long work.

### Without our data

Everything can also be made again, in this order. The switches are in the settings cell of the notebook:

| What | How | Time | Also needs |
|---|---|---|---|
| texts | `python -m src.scrape` in a terminal; it can stop and continue | about 3.5 hours | internet |
| representations | `RUN_REPRESENTATIONS = True` | a few hours | a GPU, memory for the full texts (over 10 GB), `torch`, `transformers`, `sentence-transformers` |
| clusterings | `RUN_CLUSTERING = True` | about an hour | `umap-learn`, `fast_hdbscan` |

A new scrape will not give exactly the same texts, because websites change, so the numbers will differ a little.
