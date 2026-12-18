# MailSentry — email spam detector

The interface for `notebooks/spamassassin_email_spam.ipynb`, serving the notebook's
own artifacts. Paste an email and get the verdict, its probability, the tokens that
moved it, link findings, an overall risk band — plus the dataset, the four-model
comparison and the evaluation results as charts.

Your artifacts are used as they are: `models/spam_model.pkl`,
`models/tfidf_vectorizer.pkl`, `models/model_metadata.pkl`.

---

## Setup

Put this folder at your project root, next to the `models/` and `data/` you already have:

```
your-project/
├── app/            ← from this zip (keeps your app/app.py too)
├── artifacts/      ← from this zip
├── tests/          ← from this zip
├── models/         ← yours: spam_model.pkl, tfidf_vectorizer.pkl, model_metadata.pkl
├── data/raw/       ← yours: easy_ham/, spam/
├── notebooks/      ← yours
├── requirements.txt
└── README.md
```

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --port 8000          # http://127.0.0.1:8000
```

If you would rather keep this self-contained, run it from inside the extracted
folder and copy `models/` and `data/raw/` in.

Nothing needs training to start: the artifacts and every JSON the UI reads are in
the zip. To recompute them against your own corpus:

```bash
python -m app.ml.build_artifacts     # rewrites artifacts/*.json from data/raw + models/
pytest -q                            # 102 tests
```

---

## Pages

| Page | What it shows |
|---|---|
| Dashboard | stored counts, model status, thresholds, recent scans |
| Analyze Email | verdict, probability, token contributions, link findings, risk |
| Scan History | every scan, searchable and sortable; click a subject to read the stored email |
| Mutation Lab | 14 mutations in two groups, prediction consistency as n/m, word-level diff |
| Dataset & EDA | class balance, length distributions, correlation, top TF-IDF terms |
| Model Comparison | the notebook's four classifiers, charted and sortable |
| Model Performance | confusion matrix, classification report, threshold sweep, calibration |
| Model Information | model card, dataset notes, limitations, privacy |

---

## The model, as the notebook left it

* **Input**: raw email text — subject, a blank line, then the decoded body. The
  notebook's vectoriser learned markup (`font`, `br`, `td`, `href` are its top spam
  terms), so the app passes text through **unchanged**; it does not strip HTML.
* **Vectoriser**: `TfidfVectorizer(stop_words='english', max_df=0.95, min_df=2,
  ngram_range=(1,2), max_features=10000)`, fitted on the training split only.
* **Classifier**: Logistic Regression (`class_weight='balanced'`) — the notebook's
  best model by precision, saved to `spam_model.pkl`.
* **Explanation**: for a linear model the decision is `sum(tfidf_i × coef_i) +
  intercept`, so each token's contribution is exact and the numbers add up to the
  score. Naive Bayes falls back to its log-probability difference.

### Measured on the notebook's own split (591 emails, stratified, random_state=42)

| Metric | Value |
|---|---|
| Accuracy | 0.9814 |
| Precision | 0.9886 |
| Recall | 0.8969 |
| F1 | 0.9405 |
| False positives | 1 of 494 ham (0.2%) |
| False negatives | 10 of 97 spam (10.3%) |

Confusion matrix: TN 493 · FP 1 · FN 10 · TP 87.

### The four-model comparison (same TF-IDF matrix, same split)

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **Logistic Regression** ★ | 0.9814 | 0.9886 | 0.8969 | 0.9405 |
| LinearSVC | 0.9797 | 0.9885 | 0.8866 | 0.9348 |
| Random Forest | 0.9712 | 0.9878 | 0.8351 | 0.9050 |
| Naive Bayes | 0.9594 | 0.9867 | 0.7629 | 0.8605 |

★ deployed. Precision 0.99 with recall 0.90 is the trade the notebook chose: almost
never quarantine a real email, at the cost of letting one spam in ten through.

### Thresholds

`spam_threshold = 0.50` (the notebook's tuned value, read from `model_metadata.pkl`),
`review_threshold = 0.40`. Emails scoring in `[0.40, 0.50)` are returned as
**Needs Review** instead of a verdict.

---

## Where the numbers come from

Two sources, and the UI says which:

* **Shipped artifacts** were transcribed from the notebook's own cell outputs — the
  comparison table, the classification report, the confusion matrix and the
  threshold sweep are the values your run printed.
* **`python -m app.ml.build_artifacts`** recomputes everything from `data/raw` and
  your pickles: EDA histograms, correlations, Platt calibration, the sweep, and the
  four models re-run on your split. Run it once and every panel — including the
  histograms and the correlation heatmap that show "not computed yet" — becomes
  computed from your data.

---

## API

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/analyze` | verdict, explanation, links, risk |
| POST | `/api/analyze/urls` | link analysis only |
| GET | `/api/dataset/eda` | dataset profile and distributions |
| GET | `/api/models/comparison` | the four-model benchmark |
| GET | `/api/model/metrics` · `/api/model/info` | evaluation artifact and model card |
| GET/POST | `/api/mutations/catalog` · `/api/mutations/run` | mutation lab |
| GET/DELETE | `/api/history` · `/api/history/{id}` | stored scans |
| GET | `/api/health` | app, build and model status |

Errors are always `{"error": {"code", "message", "hint"}}`; missing artifacts return
503 with the exact filenames it looked for.

```bash
curl -s localhost:8000/api/analyze -H 'Content-Type: application/json' \
  -d '{"subject":"Verify your account","body":"Your account will be suspended. Click here."}' | jq .prediction
```

---

## Privacy

* Scan history stores the **text of every analysed email** locally in SQLite so a
  past scan can be reopened. `MAILSENTRY_STORE_EMAIL_CONTENT=false` keeps verdicts
  and scores only.
* Deleting a scan deletes its stored text with the row.
* Nothing is sent anywhere: no email text, no domain lookups. Links are never
  opened, resolved or crawled.
* Logs record input lengths, not content.

---

## Tests

```bash
pytest -q     # 102 passed
```

Covers prediction and schema validation, raw-text passthrough, linear explanations,
the three-way decision and every threshold boundary, URL analysis, all 14 mutations,
history storage/deletion/search/re-analysis, and the two notebook endpoints. API
tests run against a small fixture model built in the session, so they exercise the
real inference path in under a second without touching your pickles.

---

## Known limitations

* Bag-of-words: no word order, no sender reputation, no headers, no attachments.
* The model reads HTML markup as a spam signal, so plain-text spam scores lower.
* Recall is the weak side: roughly one spam email in ten gets through at 0.50.
* Corpus is 2002–2003 English email; tactics have moved on.
* URL analysis is static string inspection, never a lookup.
* Single-process SQLite history; local use only.
