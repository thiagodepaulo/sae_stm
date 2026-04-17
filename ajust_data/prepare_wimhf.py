"""
Prepare wimhf datasets for the sae_stm model.

For each dataset:
  1. Load JSONL, filter English and ties (label == -1)
  2. Split train / val / test  (80 / 10 / 10)
  3. Embed all unique texts with OpenAI text-embedding-3-small
  4. Build BOW using WhiteSpacePreprocessingStopwords (fitted on train only)
  5. Save:  df.jsonl  |  texts.json  |  emb.npy  |  bow.npz  |  vocab.txt
  6. Append new entries to data_configs.yaml

Usage:
  OPENAI_API_KEY=<key> python prepare_wimhf.py [--datasets chatbot_arena hh_rlhf ...]
"""

import argparse
import json
import os
import string
import sys
import time
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

import numpy as np
import pandas as pd
import yaml
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT     = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CONFIGS  = ROOT / "data_configs.yaml"

# Path to WhiteSpacePreprocessingStopwords
SAE_SIMPLE_DIR = Path(__file__).resolve().parents[2] / "sae_simple"
sys.path.insert(0, str(SAE_SIMPLE_DIR))

from preprocessing import WhiteSpacePreprocessingStopwords

ALL_DATASETS = [
    # "chatbot_arena",
    "community_alignment",
    "hh_rlhf",
    "pku",
    "reddit",
    "tulu",
]

VOCAB_SIZE   = 10_000
MAX_DF       = 0.95

# ---------------------------------------------------------------------------
# Text preprocessing helpers
# ---------------------------------------------------------------------------
try:
    from nltk.corpus import stopwords as _nltk_stop
    from gensim.utils import deaccent as _deaccent
    _STOPWORDS = set(_nltk_stop.words("english"))
    _HAS_DEPS  = True
except Exception as e:
    print(f"[warn] nltk/gensim unavailable ({e}), stopwords disabled")
    _STOPWORDS = set()
    _HAS_DEPS  = False
    def _deaccent(t): return t


def _clean_text(text: str, stopwords: set, remove_numbers: bool = True) -> str:
    """Apply the same transformations as WhiteSpacePreprocessingStopwords."""
    text = _deaccent(text.lower())
    text = text.translate(str.maketrans(string.punctuation, " " * len(string.punctuation)))
    if remove_numbers:
        text = text.translate(str.maketrans("0123456789", " " * len("0123456789")))
    text = " ".join(w for w in text.split() if len(w) > 0 and w not in stopwords)
    return text


def build_vectorizer_from_train(train_texts: list[str]):
    """
    Fit vocabulary using WhiteSpacePreprocessingStopwords on train texts.
    Returns a CountVectorizer fitted with that vocabulary.
    """
    sp = WhiteSpacePreprocessingStopwords(
        documents=train_texts,
        stopwords_list=list(_STOPWORDS),
        vocabulary_size=VOCAB_SIZE,
        max_df=MAX_DF,
        min_words=1,
        remove_numbers=True,
    )
    preprocessed_docs, _, vocabulary, _ = sp.preprocess()

    vectorizer = CountVectorizer(vocabulary=vocabulary)
    vectorizer.fit(preprocessed_docs)
    return vectorizer, vocabulary


def transform_texts(texts: list[str], vectorizer: CountVectorizer):
    """
    Apply the same text cleaning as WhiteSpacePreprocessingStopwords,
    then transform with a pre-fitted vectorizer.
    """
    cleaned = [_clean_text(t, _STOPWORDS) for t in texts]
    return vectorizer.transform(cleaned)


# ---------------------------------------------------------------------------
# OpenAI embeddings
# ---------------------------------------------------------------------------
def embed_texts(texts, model="text-embedding-3-small", batch_size=512):
    """Return (N, D) float32 numpy array of embeddings."""
    try:
        from openai import OpenAI
    except ImportError:
        sys.exit("openai package not found. Install it with: pip install openai")

    client = OpenAI()
    all_embs = []
    for i in tqdm(range(0, len(texts), batch_size), desc="  embedding"):
        batch = [t[:8_000] for t in texts[i: i + batch_size]]
        for attempt in range(5):
            try:
                resp = client.embeddings.create(input=batch, model=model)
                all_embs.extend([e.embedding for e in resp.data])
                break
            except Exception as exc:
                wait = 2 ** attempt
                print(f"[retry {attempt+1}] {exc} — waiting {wait}s")
                time.sleep(wait)
        else:
            sys.exit("OpenAI embedding failed after 5 retries.")
    return np.array(all_embs, dtype=np.float32)


# ---------------------------------------------------------------------------
# Load + normalise raw dataset
# ---------------------------------------------------------------------------
def load_raw(name: str) -> pd.DataFrame:
    path = DATA_DIR / name / f"{name}.json"
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    df = pd.DataFrame(rows)

    # normalise language column
    lang_col = "language" if "language" in df.columns else \
               "assigned_lang" if "assigned_lang" in df.columns else None
    if lang_col:
        df = df[df[lang_col].str.lower().str.startswith("en")].copy()

    # remove ties
    df = df[df["label"] != -1].copy()

    # chosen / rejected based on label
    df["chosen"]   = df.apply(lambda r: r["response_A"] if r["label"] == 1 else r["response_B"], axis=1)
    df["rejected"] = df.apply(lambda r: r["response_B"] if r["label"] == 1 else r["response_A"], axis=1)

    df = df.reset_index(drop=True)
    df["u_id"] = df.index
    return df[["u_id", "prompt", "chosen", "rejected"]]


# ---------------------------------------------------------------------------
# Build split artefacts
# ---------------------------------------------------------------------------
def process_split(df_split, all_texts, all_embs, vectorizer, split_label):
    """
    Given a split DataFrame, return:
      - texts   : list[str]  unique texts in this split
      - emb     : (N, D) array
      - bow     : sparse (N, V) matrix
      - df_out  : DataFrame with *_emb_idx and *_bow_idx columns
    """
    # collect unique texts preserving order
    seen, texts = {}, []
    for col in ("prompt", "chosen", "rejected"):
        for t in df_split[col]:
            if t not in seen:
                seen[t] = len(texts)
                texts.append(t)

    # look up pre-computed global embeddings
    text_to_global = {t: all_texts.index(t) for t in texts if t in all_texts}
    missing = [t for t in texts if t not in text_to_global]
    if missing:
        print(f"  [warn] {len(missing)} texts not found in global cache — embedding now…")
        miss_embs = embed_texts(missing)
        for t, e in zip(missing, miss_embs):
            text_to_global[t] = len(all_texts)
            all_texts.append(t)
            all_embs.append(e)

    local_embs = np.array([all_embs[text_to_global[t]] for t in texts], dtype=np.float32)
    bow_matrix = transform_texts(texts, vectorizer)

    df_out = df_split.copy()
    df_out["prompt_emb_idx"]   = df_out["prompt"].map(lambda t: seen[t])
    df_out["chosen_emb_idx"]   = df_out["chosen"].map(lambda t: seen[t])
    df_out["rejected_emb_idx"] = df_out["rejected"].map(lambda t: seen[t])
    df_out["prompt_bow_idx"]   = df_out["prompt_emb_idx"]
    df_out["chosen_bow_idx"]   = df_out["chosen_emb_idx"]
    df_out["rejected_bow_idx"] = df_out["rejected_emb_idx"]

    return texts, local_embs, bow_matrix, df_out


# ---------------------------------------------------------------------------
# Save artefacts
# ---------------------------------------------------------------------------
def save_split(out_dir, prefix, texts, emb, bow, df):
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / f"texts_{prefix}.json", "w") as f:
        json.dump(texts, f, ensure_ascii=False)

    np.save(out_dir / f"emb_{prefix}.npy", emb)
    sparse.save_npz(str(out_dir / f"bow_{prefix}.npz"), bow)
    df.to_json(out_dir / f"df_{prefix}.jsonl", orient="records", lines=True)


def save_vocab(vocabulary: list, out_dir: Path):
    with open(out_dir / "vocab.txt", "w") as f:
        f.write("\n".join(vocabulary))


# ---------------------------------------------------------------------------
# Update data_configs.yaml
# ---------------------------------------------------------------------------
def update_configs(name: str):
    with open(CONFIGS) as f:
        cfg = yaml.safe_load(f) or {}

    if name in cfg:
        print(f"  [skip] {name} already in data_configs.yaml")
        return

    cfg[name] = {
        "dts_name": name,
        "dts_path": str(DATA_DIR / name),
        "vocab_file": "vocab.txt",
        "prefix_columns": [],
        "train": {
            "df_file":  "df_train.jsonl",
            "text_file": "texts_train.json",
            "emb_file":  "emb_train.npy",
            "bow_file":  "bow_train.npz",
        },
        "dev": {
            "df_file":  "df_val.jsonl",
            "text_file": "texts_val.json",
            "emb_file":  "emb_val.npy",
            "bow_file":  "bow_val.npz",
        },
        "test": {
            "df_file":  "df_test.jsonl",
            "text_file": "texts_test.json",
            "emb_file":  "emb_test.npy",
            "bow_file":  "bow_test.npz",
        },
    }

    with open(CONFIGS, "w") as f:
        yaml.dump(cfg, f, allow_unicode=True, sort_keys=False)
    print(f"  [ok] added {name} to data_configs.yaml")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def prepare(name: str, max_samples: int | None):
    out_dir = DATA_DIR / name
    print(f"\n{'='*60}\n{name}\n{'='*60}")

    # ---- load ----
    df = load_raw(name)
    print(f"  loaded {len(df)} rows (English, no ties)")
    if max_samples and len(df) > max_samples:
        df = df.sample(max_samples, random_state=42).reset_index(drop=True)
        print(f"  sampled to {len(df)} rows")

    # ---- split ----
    df_train, df_tmp = train_test_split(df, test_size=0.2, random_state=42)
    df_val,   df_test = train_test_split(df_tmp, test_size=0.5, random_state=42)
    df_train = df_train.reset_index(drop=True)
    df_val   = df_val.reset_index(drop=True)
    df_test  = df_test.reset_index(drop=True)
    print(f"  train={len(df_train)}  val={len(df_val)}  test={len(df_test)}")

    # ---- global embedding cache ----
    all_unique = list({
        t for sub in (df_train, df_val, df_test)
        for col in ("prompt", "chosen", "rejected")
        for t in sub[col]
    })
    print(f"  {len(all_unique)} unique texts — embedding with OpenAI…")
    all_embs_arr = embed_texts(all_unique)
    all_texts_list: list[str] = list(all_unique)
    all_embs_list: list[np.ndarray] = list(all_embs_arr)

    # ---- BOW vectorizer fitted on train (WhiteSpacePreprocessingStopwords) ----
    train_texts = list({t for col in ("prompt", "chosen", "rejected") for t in df_train[col]})
    print(f"  fitting BOW vectorizer on {len(train_texts)} train texts…")
    vectorizer, vocabulary = build_vectorizer_from_train(train_texts)
    save_vocab(vocabulary, out_dir)
    print(f"  vocabulary size: {len(vocabulary)}")

    # ---- per-split artefacts ----
    for split_label, df_split in [("train", df_train), ("val", df_val), ("test", df_test)]:
        print(f"  processing split: {split_label}")
        texts, emb, bow, df_out = process_split(
            df_split, all_texts_list, all_embs_list, vectorizer, split_label
        )
        save_split(out_dir, split_label, texts, emb, bow, df_out)
        print(f"    texts={len(texts)}  emb={emb.shape}  bow={bow.shape}")

    update_configs(name)
    print(f"  done → {out_dir}")


def main():
    parser = argparse.ArgumentParser(description="Prepare wimhf datasets")
    parser.add_argument("--datasets", nargs="+", default=ALL_DATASETS,
                        choices=ALL_DATASETS, metavar="NAME",
                        help="Datasets to process (default: all)")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Max rows per dataset (useful for testing)")
    args = parser.parse_args()

    for name in args.datasets:
        prepare(name, args.max_samples)

    print("\nAll done.")


if __name__ == "__main__":
    main()
