# MailSentry

A local-first email spam detection application powered by a trained classifier on the **SpamAssassin corpus**. It runs behind a FastAPI service with a server-rendered page and a vanilla-JS front end — no build step, no CDN, no outbound network calls.

## Table of Contents

- [What It Does](#1-what-it-does)
- [Tech Stack](#2-tech-stack)
- [Architecture](#3-architecture)
- [Email Model](#4-the-email-model)
- [Design Decisions](#5-design-decisions)
- [Application Pages](#6-pages)
- [API Reference](#7-api)
- [Installation and Setup](#8-setup)
- [Configuration](#9-configuration)
- [Testing](#10-testing)
- [Deployment](#11-deployment-render)
- [Privacy and Security](#12-privacy-and-security)
- [Limitations](#13-limitations)
- [Project Structure](#14-project-layout)
- [Troubleshooting](#15-troubleshooting)
- [Contributing](#16-contributing)
- [License](#17-license)

---

## 1. What It Does

**Email Analysis** — paste an email subject and body. You get:

- A verdict (Spam / Legitimate / Needs Review) and its probability.
- The tokens that moved the score, with their exact contributions.
- The email text with those tokens highlighted.
- An overall risk band and the arithmetic behind it.
- Every analysis stored locally so it can be reopened, searched and deleted.

**Notebook Pages** — datasets and model comparisons are rendered in the UI rather than left in the notebook:

- Class balance and length distributions.
- Correlations and top TF-IDF terms.
- Four-classifier benchmark.
- Confusion matrix.
- Threshold sweep and calibration curve.

---

## 2. Tech Stack

| Category | Technologies |
|---|---|
| Backend | Python, FastAPI |
| Machine Learning | Scikit-learn, Logistic Regression, TF-IDF |
| Data Processing | Pandas |
| Frontend | HTML, CSS, Vanilla JavaScript |
| Visualisation | Charts rendered in the application |
| Database | SQLite |
| Model Storage | Joblib / Pickle |
| Testing | Pytest |
| Deployment | Render |

---

## 3. Architecture

```text
Browser (app/templates/index.html + static/js/app.js + static/css/style.css)
        │  JSON over HTTP
        ▼
FastAPI (app/main.py)
        │
        ├── api/routes/      analyze, mutations, model, notebook, history
        ├── schemas/         Pydantic request/response contracts
        ├── services/        business logic — prediction, explanation, uncertainty,
        │                    risk, mutations, history
        ├── ml/              model loading, feature extraction, training scripts
        └── storage/         SQLite (scan history)
```

Routes validate input, call a service, return a schema. No business logic lives in a route, and no route touches a model directly — it asks the registry for one.

The model is loaded lazily on the first request and cached; nothing is trained at startup. A missing artifact produces a clean `503` naming the exact file, never a stack trace.

---

## 4. The Email Model

**Corpus** — SpamAssassin public corpus `20030228` (`easy_ham` + `spam`):

3,000 messages, 45 duplicates removed → **2,955** (2,472 ham / 483 spam).

**Pipeline**

1. Parse each message (`email.message_from_bytes`, compat32), keep `text/plain` else `text/html`, decode with the part charset, prepend the Subject.
2. Feed **raw** text to the vectoriser — markup included, because the model learned it (its top spam terms are `font`, `br`, `td`, `href`). Stripping HTML would move the input away from training.
3. `TfidfVectorizer(stop_words='english', max_df=0.95, min_df=2, ngram_range=(1,2), max_features=10000)`, fitted on the training split.
4. **Logistic Regression** (`class_weight='balanced'`) — best precision of four.

**Measured on the notebook's held-out split** (591 emails, stratified 80/20, `random_state=42`):

| Metric | Value |
|---|---|
| Accuracy | 0.9814 |
| Precision | 0.9886 |
| Recall | 0.8969 |
| F1 | 0.9405 |
| False positives | 1 of 494 ham (0.2%) |
| False negatives | 10 of 97 spam (10.3%) |

Confusion matrix: TN 493 · FP 1 · FN 10 · TP 87.

**Model comparison** (same TF-IDF matrix, same split):

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **Logistic Regression** ★ | 0.9814 | 0.9886 | 0.8969 | 0.9405 |
| LinearSVC | 0.9797 | 0.9885 | 0.8866 | 0.9348 |
| Random Forest | 0.9712 | 0.9878 | 0.8351 | 0.9050 |
| Naive Bayes | 0.9594 | 0.9867 | 0.7629 | 0.8605 |

★ Deployed model.

**Thresholds** — `spam = 0.50` (the notebook's tuned value, read from `model_metadata.pkl`), `review = 0.40`. Emails in `[0.40, 0.50)` are returned as *Needs Review* instead of a verdict.

**Explanation** — for a linear model the decision is `Σ tfidfᵢ × coefᵢ + intercept`, so each token's contribution is exact and the numbers add up to the score.

---

## 5. Design Decisions

| Decision | Why |
|---|---|
| Raw text into the email vectoriser | The model was trained on markup; cleaning the input silently degrades accuracy |
| Thresholds read from artifacts, never hard-coded 0.5 | The tuned value is a measured decision, not a default |
| Three-way verdict (Spam / Needs Review / Legitimate) | A review band is honest about uncertainty |
| Model score vs calibrated probability labelled separately | Platt scaling is fitted only when the artifacts carry it |
| SQLite, not an ORM | One table, no extra dependency |
| Vanilla JS, no framework, no build step | One HTML page, one script, one stylesheet — auditable |

---

## 6. Pages

| Page | Contents |
|---|---|
| Dashboard | Stored counts, model status, thresholds, recent scans |
| Analyze | Verdict, probability, token contributions, highlighted text, risk band |
| Scan History | Every scan, searchable (`?q=`), four sort orders, score sparkline, read-only detail drawer |
| Mutation Lab | 14 mutations in two groups, prediction consistency as n/m, word-level diff |
| Dataset & EDA | Class balance, length histograms, correlation heatmap, top TF-IDF terms, preprocessing example |
| Model Comparison | The classifiers from the notebook, charted and sortable |
| Model Performance | Confusion matrix, per-class report, threshold sweep, calibration curve |
| Model Information | Model card, dataset notes, limitations, privacy |

---

## 7. API

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/analyze` | Email verdict, explanation, risk |
| GET | `/api/dataset/eda` | Dataset profile and distributions |
| GET | `/api/models/comparison` | The model benchmark |
| GET | `/api/model/metrics`, `/api/model/info` | Evaluation artifact and model card |
| GET/POST | `/api/mutations/catalog`, `/api/mutations/run` | Mutation lab |
| GET/DELETE | `/api/history`, `/api/history/{id}` | Stored scans |
| GET | `/api/health` | App, build and model status |

Errors are always `{"error": {"code", "message", "hint"}}`. Missing artifacts → 503, validation failures → 422, inference failures → 500 with no stack trace in the body.

**Example request**

```bash
curl -s localhost:8000/api/analyze \
  -H 'Content-Type: application/json' \
  -d '{"subject":"Verify your account","body":"Your account will be suspended. Click here."}' \
  | jq .prediction
```

---

## 8. Setup

### Prerequisites

- Python 3.12
- pip
- Git

### Installation

```bash
git clone <repository-url>
cd <repository-directory>

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

### Run the Application

```bash
uvicorn app.main:app --port 8000
```

Open the application at:

```text
http://127.0.0.1:8000
```

Artifacts expected:

```text
models/
  spam_model.pkl
  tfidf_vectorizer.pkl
  model_metadata.pkl

artifacts/
  metrics.json
  eda.json
  model_comparison.json
  model_info.json
```

The loader accepts artifacts written by `joblib.dump` (what the notebooks do) or `pickle.dump` — it tries joblib first and falls back.

**Rebuild the evaluation artifacts**

```bash
python -m app.ml.build_artifacts \
    --data data/raw --models models --out artifacts
```

---

## 9. Configuration

MailSentry supports configuration through environment variables.

| Variable | Purpose |
|---|---|
| `MAILSENTRY_STORE_EMAIL_CONTENT` | Controls whether analysed email content is stored in scan history |
| `MAILSENTRY_DB_PATH` | Sets the SQLite database path |

For example, to store only verdicts and scores:

```bash
MAILSENTRY_STORE_EMAIL_CONTENT=false
```

The application uses its configured defaults when optional environment variables are not provided.

---

## 10. Testing

Run the test suite:

```bash
pytest -q
```

**Expected tests:** 89 (email-only build).

Coverage includes:

- Prediction and schema validation.
- Raw-text passthrough.
- Linear model explanations.
- Three-way decision and every threshold boundary.
- All 14 mutations.
- History storage, search, deletion and re-analysis.
- Notebook endpoints.

API tests run against small fixture models built in the session, so they exercise the real inference paths in about a second without touching the shipped artifacts.

---

## 11. Deployment (Render)

| Field | Value |
|---|---|
| Language | Python 3 |
| Build Command | `pip install -r requirements.txt` |
| Start Command | `uvicorn app.main:app --host 0.0.0.0 --port $PORT` |
| Root Directory | Blank if `app/` is at the repo root |
| Environment Variables | `PYTHON_VERSION=3.12.7`, optional `MAILSENTRY_STORE_EMAIL_CONTENT=false` |

**Deployment considerations**

1. The model artifacts must be committed to the repository (Render builds from Git, not your machine).
2. `--host 0.0.0.0 --port $PORT` is mandatory.
3. SQLite history is ephemeral on Render's filesystem — it resets on every deploy unless a persistent disk is mounted and `MAILSENTRY_DB_PATH` points at it.

---

## 12. Privacy and Security

- Scan history stores the analysed text locally in SQLite so a past scan can be reopened. `MAILSENTRY_STORE_EMAIL_CONTENT=false` keeps verdicts and scores only.
- Deleting a scan deletes its stored text with the row.
- Nothing is transmitted anywhere: no email text is sent to external services.
- Logs record input lengths, not content. Error responses never echo the submitted text.
- Input is capped (subject 400 chars, body 40,000 chars) and null bytes are rejected.

---

## 13. Limitations

- **Bag-of-words:** The model does not understand word order, sender identity, headers or attachments.
- The email model reads HTML markup as a spam signal; plain-text spam may score lower.
- Email recall is the weaker metric — roughly one spam email in ten is missed at the 0.50 threshold.
- The training corpus dates from 2002–2003, so it may not represent current spam patterns.
- The SpamAssassin notebook fitted its vectoriser on all rows before splitting, so its reported scores are optimistic. The app ships a leakage-free twin beside it for comparison.
- Single-process SQLite; intended for local or single-instance use.

---

## 14. Project Layout

```text
app/
  main.py                 FastAPI app, static files, error handlers
  config.py               Settings from environment
  api/routes/              Analyze, mutations, model, notebook, history
  schemas/                 Pydantic models
  services/                Prediction, explanation, uncertainty, risk,
                           mutations, history
  ml/
    email_model.py         Loads email artifacts, scores and explains
    build_artifacts.py     Email evaluation → metrics / EDA / comparison / model card
    model_loader.py        Lazy model registry
    preprocessing.py       Email text preprocessing and HTML helpers
  templates/
    index.html             UI
  static/
    css/style.css          Application styling
    js/app.js              Front-end behaviour
models/                    Fitted model artifacts
artifacts/                 Evaluation JSON read by the UI
data/                      Email corpus
tests/                     Automated tests
```

---

## 15. Troubleshooting

| Issue | Possible cause / solution |
|---|---|
| Model artifact not found | Check that the required `.pkl` files exist in the expected `models/` directory. |
| Application returns `503` | The model may not have loaded because an artifact is missing or invalid. Check the error message for the exact file. |
| Module import errors | Activate the virtual environment and install dependencies using `pip install -r requirements.txt`. |
| Port already in use | Stop the process using port 8000 or run the application on another available port. |
| History disappears after deployment | Render's local filesystem is ephemeral. Configure a persistent disk and set `MAILSENTRY_DB_PATH`. |
| Tests fail | Confirm dependencies are installed and run `pytest -q` from the repository root. |

---

## 16. Contributing

Contributions and improvements are welcome.

1. Fork the repository.
2. Create a separate branch for your changes.
3. Keep business logic in services rather than API routes.
4. Add or update tests for modified functionality.
5. Run the test suite using `pytest -q`.
6. Submit a pull request describing the changes and their purpose.

Keep model evaluation reproducible and document any changes to datasets, preprocessing, thresholds or model artifacts.

---

## 17. License

No license has been specified for this project yet. Add a license before distributing or reusing the source code under an open-source license.
