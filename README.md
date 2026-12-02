# Mental Health Text Classification

**CSS 324 · NLP project.** Classifying short social-media texts into 7 mental-health categories:
Anxiety, Bipolar, Depression, Normal, Personality disorder, Stress, Suicidal.

The project goes from raw data to a web demo: data cleaning → EDA → classical models on three feature sets →
fine-tuned transformers → Suicidal-safety threshold → robustness checks over seeds → error analysis.

> **Not a medical tool.** This is a student project. It cannot diagnose anything and it makes mistakes.

## Results (test set, 7 581 texts)

| Model | macro-F1 | Suicidal recall |
|---|---|---|
| **RoBERTa (head+tail tokens) + TF-IDF ensemble + Suicidal threshold** | **0.76** | **0.91** |
| RoBERTa (head+tail tokens) + Suicidal threshold | 0.755 ± 0.006 | 0.909 ± 0.002 |
| RoBERTa (head+tail tokens), plain argmax | 0.772 ± 0.008 | 0.78 |
| DeBERTa-v3-base | 0.757 | 0.76 |
| TF-IDF + LightGBM (best classical) | 0.692 | 0.69 |
| TF-IDF + LightGBM + Suicidal threshold | 0.653 | 0.92 |

`± ` = std over 3 training seeds (notebook 08). Rows without it are a single run.

**Best model: fine-tuned `roberta-base` with a Suicidal threshold** — about 0.75–0.76 macro-F1 while catching
91% of suicidal texts. The threshold labels a text Suicidal whenever p(Suicidal) ≥ 0.12 (tuned on validation for
recall ≥ 0.92), because missing a suicidal text is worse than a false alarm. It costs ~0.02 macro-F1, mostly
as Depression texts flagged as Suicidal. The web demo uses this model.

## Dataset

[Sentiment Analysis for Mental Health](https://www.kaggle.com/datasets/suchintikasarkar/sentiment-analysis-for-mental-health)
(Kaggle) — `Combined Data.csv`, 53 043 texts collected from Reddit and Twitter.
Strong class imbalance: Normal 31% ... Personality disorder 1.8% of the cleaned data.

## What we did

### 1. Cleaning — [`01_cleaning`](notebooks/01_cleaning.ipynb)
53 043 → 50 632 texts. Removed empty texts, Excel `#NAME?` artifacts, non-English posts
(langdetect **and** a low English-stopword ratio — langdetect alone flagged English suicidal posts),
exact and normalized duplicates, and texts with conflicting labels. Fixed mojibake (`ftfy`) and HTML entities.
Stratified split 70/15/15; duplicates are removed **before** splitting to avoid leakage.

### 2. EDA — [`02_eda`](notebooks/02_eda.ipynb)
Class balance, text length, short vs long texts (top words, characteristic words by log-odds, word clouds),
style features, vocabulary overlap between classes. Two findings shaped everything after:
- **Length bias.** Normal is mostly tweets (median 10 words), the other classes are mostly Reddit posts (87–135 words).
- **Formatting leak.** ~20% of long Depression texts were already pre-processed by the dataset's source
  (lowercased, no punctuation, WordNet-lemmatized: `was → wa`). Other classes almost never look like that.

### 3. Fixing the formatting leak — [`06_format_artifact`](notebooks/06_format_artifact.ipynb)
A first RoBERTa scored 0.806 macro-F1, but counterfactual tests showed it recognized Depression by **format**:
lowercasing an Anxiety or Stress post and removing its punctuation turned 91–96% of them into "Depression"
(macro-F1 0.80 → 0.37). TF-IDF leaked through lemma tokens (`wa` was its 20th most important feature).
Fix: `src.common.normalize` brings **every** text to the same format as that source, so the format no longer
carries the label. After the fix both counterfactual tests change 0% of RoBERTa's predictions.
The honest score is lower (0.77) — the earlier number was inflated.

### 4. Classical models — [`03_classical`](notebooks/03_classical.ipynb)
3 feature sets × 4 classifiers, hyper-parameters tuned on validation, `class_weight='balanced'` everywhere.

| test macro-F1 | LogReg | Decision tree | Random forest | LightGBM |
|---|---|---|---|---|
| TF-IDF (1–2 grams, 50k) | 0.685 | 0.518 | 0.610 | **0.692** |
| Sentence embeddings (all-mpnet-base-v2, frozen) | 0.615 | 0.418 | 0.549 | 0.669 |
| LDA topics (K chosen on validation) | 0.389 | 0.391 | 0.445 | 0.488 |

Extra experiments in the same notebook, none of which helped:
- **PCA** on embeddings (32–512 dims): every reduction lowered macro-F1.
- **SMOTE** for small classes: higher precision but *lower* recall for the small classes; LightGBM unchanged.
- **Cutting long posts into short fragments** (to fight the length bias): fewer short texts mistaken for
  Normal, but just as many new errors on Normal itself — fragments inherit noisy labels.

### 5. Transformers — [`04_bert_finetune`](notebooks/04_bert_finetune.ipynb), [`04b_dep_vs_suicidal`](notebooks/04b_dep_vs_suicidal.ipynb)
Fine-tuned end-to-end with class-weighted cross-entropy and early stopping on validation macro-F1
(max 256 tokens, RTX 3060 6 GB).

| Variant | test macro-F1 | Verdict |
|---|---|---|
| `roberta-base`, first 256 tokens | 0.767 | baseline |
| `roberta-base`, first 128 + last 128 tokens | 0.780 | +0.003 ± 0.009 over 3 seeds — no reliable gain |
| `microsoft/deberta-v3-base` | 0.757 | weaker; needs more epochs, 3× slower per epoch |
| RoBERTa + separate Depression-vs-Suicidal specialist | 0.779 | no gain |
| RoBERTa + TF-IDF ensemble (averaged probabilities) | 0.782 | +0.005 ± 0.002 over 3 seeds — small but consistent |

### 6. Suicidal threshold — [`05_threshold_tuning`](notebooks/05_threshold_tuning.ipynb)
Plain argmax finds only ~76–78% of suicidal texts. A threshold on p(Suicidal), tuned on validation, raises recall to
0.91 on test. Per-class weights were also tried: +0.006 macro-F1, but they flipped confident answers on real
inputs (p(Anxiety) = 0.68 became "Depression"), so they were dropped.

### 7. Seeds — [`08_seeds`](notebooks/08_seeds.ipynb)
Every transformer number above is one run. Retraining with 3 seeds showed a seed-to-seed spread of ±0.01 —
as large as the differences between our best variants. That is why the head+tail gain is reported as not reliable.

### 8. Error analysis — [`07_error_analysis`](notebooks/07_error_analysis.ipynb)
- **More than half of all errors (~55%) are Depression ↔ Suicidal.** About 20% of Depression texts explicitly mention suicide.
- **Label noise.** Among texts where the model is ≥ 90% sure of another class there are clear labeling errors:
  "Do it you got this!" labeled Suicidal, detailed suicide plans labeled Depression.
  Labels seem to follow the source (subreddit), not the content, which caps achievable accuracy.
- **Hardest texts are 31–150 words long** (~73% accuracy). Short texts are easy only because 89% of them are Normal.

## Web demo

Type how you feel, get the closest category and the probabilities for all classes.
If the Suicidal threshold fires, the page shows a support box with a link to [findahelpline.com](https://findahelpline.com).
Non-English input is rejected, because the model was trained on English only.

```bash
.venv/Scripts/uvicorn app:app --port 8000   # then open http://localhost:8000
```

The app needs the trained model in `models/roberta_headtail/` — download `roberta_headtail.zip` from the
[Releases](../../releases) page and unzip it into `models/`, or train it with notebook 04.

## How to run

```bash
python -m venv .venv
.venv/Scripts/pip install torch --index-url https://download.pytorch.org/whl/cu124   # GPU build
.venv/Scripts/pip install -r requirements.txt
```

Run the notebooks in order: `01 → 02 → 03 → 04 → 04b → 05 → 06 → 07 → 08`.
Each one saves what the next one needs (`data/clean.csv`, `outputs/probs_*.npy`, `outputs/results.csv`).
Notebook 04 takes ~25 min per RoBERTa model on a 6 GB GPU; 08 trains 4 more models (~1.5 h).
Notebook text is in Russian; code and outputs are self-explanatory.

## Project structure

```
Combined Data.csv          raw dataset
notebooks/                 01–08, the whole pipeline
src/common.py              paths, labels, text normalization, evaluation, Suicidal threshold
src/train.py               transformer fine-tuning and inference
app.py, web/index.html     web demo (FastAPI + one HTML page)
outputs/results.csv        every model's metrics on val and test
outputs/thresholds.json    tuned Suicidal thresholds and ensemble weight
outputs/figs/              figures from the notebooks
outputs/before_norm/       results before the formatting-leak fix, for comparison
```

## Limitations

- Labels come from where a post was published, not from clinical assessment, and are noisy between Depression and Suicidal.
- Short texts are almost all Normal in the data, so short texts about stress or anxiety are often classified as Normal.
- English only. One train/val/test split; transformer results vary by about ±0.01 between seeds.
