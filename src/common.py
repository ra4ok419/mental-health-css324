"""Shared paths, constants, text normalization and evaluation for notebooks 01-06."""
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "Combined Data.csv"
DATA = ROOT / "data"
OUT = ROOT / "outputs"
DATA.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)
CLEAN = DATA / "clean.csv"
RESULTS = OUT / "results.csv"

SEED = 42
LABELS = ["Anxiety", "Bipolar", "Depression", "Normal", "Personality disorder", "Stress", "Suicidal"]
SUICIDAL = LABELS.index("Suicidal")


NEGATIONS = {"no", "not", "nor", "never", "none", "nobody", "nothing", "neither", "nowhere"}


@lru_cache(maxsize=None)
def _lemma(w):
    from nltk.stem import WordNetLemmatizer  # lazy: nltk data is downloaded in 01
    return WordNetLemmatizer().lemmatize(w)  # cached per word, so the cheap constructor runs once per unique word


def normalize(t):
    """Bring every text to the format of the pre-processed Depression source:
    lower, no punctuation, digits -> 0, negations expanded, WordNet lemma per token.
    Already-processed texts are (almost) a fixed point, so format stops leaking the class."""
    t = t.lower().replace("[url]", " ").replace("[user]", " ")
    t = re.sub(r"\b(can|won)['’ ]t\b", lambda m: {"can": "can not", "won": "will not"}[m[1]], t)
    t = re.sub(r"(\w)n['’ ]t\b", r"\1 not", t)  # don't / don t -> do not
    t = re.sub(r"\d+", "0", t)
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    return " ".join(_lemma(w) for w in t.split())


@lru_cache(maxsize=1)
def _stop():
    from nltk.corpus import stopwords
    stop = set(stopwords.words("english"))
    return (stop | {_lemma(w) for w in stop}) - NEGATIONS  # lemmatized stopwords too: was -> wa, has -> ha


def clean_for_tfidf(norm_text):
    """normalize() output -> tokens for TF-IDF/LDA: drop stopwords (keep negations), 1-char tokens and digits."""
    stop = _stop()
    return " ".join(w for w in norm_text.split() if w not in stop and len(w) > 1 and w.isalpha())


def load_clean():
    df = pd.read_csv(CLEAN, keep_default_na=False)
    df["y"] = df["status"].map(LABELS.index)
    return {s: df[df.split == s].reset_index(drop=True) for s in ("train", "val", "test")}


def scores(y, pred):
    rec = recall_score(y, pred, labels=range(len(LABELS)), average=None, zero_division=0)
    return {
        "macro_f1": f1_score(y, pred, average="macro"),
        "accuracy": accuracy_score(y, pred),
        "suicidal_recall": rec[SUICIDAL],
        **{f"recall_{l}": r for l, r in zip(LABELS, rec)},
    }


def evaluate(name, split_df, proba, pred=None, save=True):
    """Score one model on one split; overall + short/long groups. Saves probs and upserts results.csv."""
    assert proba.shape == (len(split_df), len(LABELS)), proba.shape
    assert np.allclose(proba.sum(1), 1, atol=1e-3), "rows must be probabilities"
    split = split_df.split.iloc[0]
    pred = proba.argmax(1) if pred is None else pred
    y = split_df.y.values
    row = {"model": name, "split": split, **scores(y, pred)}
    for g in ("short", "long"):
        m = (split_df.length_group == g).values
        row[f"macro_f1_{g}"] = f1_score(y[m], pred[m], average="macro")
    if save:
        np.save(OUT / f"probs_{name}_{split}.npy", proba.astype(np.float32))
        res = pd.read_csv(RESULTS) if RESULTS.exists() else pd.DataFrame()
        if len(res):
            res = res[~((res.model == name) & (res.split == split))]
        pd.concat([res, pd.DataFrame([row])]).to_csv(RESULTS, index=False)
    return row


TARGET_RECALL = 0.92  # on val; margin over the 0.90 we need on test (recall drops ~0.01 on new data)


def predict_with_threshold(p, t=None):
    """argmax, but Suicidal whenever p(Suicidal) >= t."""
    pred = p.argmax(1)
    if t is not None:
        pred[p[:, SUICIDAL] >= t] = SUICIDAL
    return pred


def tune_suicidal(p, y, target=TARGET_RECALL, grid=np.linspace(0.02, 0.98, 97)):
    """Threshold with the best macro-F1 among those reaching Suicidal recall >= target. Returns (t, curve)."""
    rows = []
    for t in grid:
        pred = predict_with_threshold(p, t)
        s = pred == SUICIDAL
        rows.append({"t": t, "suicidal_recall": recall_score(y == SUICIDAL, s),
                     "suicidal_precision": precision_score(y == SUICIDAL, s, zero_division=0), "macro_f1": f1_score(y, pred, average="macro")})
    curve = pd.DataFrame(rows)
    ok = curve[curve.suicidal_recall >= target]
    t = ok.loc[ok.macro_f1.idxmax(), "t"] if len(ok) else curve.t.min()
    return round(float(t), 2), curve
