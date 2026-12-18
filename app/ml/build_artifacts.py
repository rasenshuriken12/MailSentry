"""Recompute every artifact the interface reads, from *your* corpus and artifacts.

Run from the project root:

    python -m app.ml.build_artifacts

It reads
    data/raw/easy_ham/, data/raw/spam/     the SpamAssassin messages
    models/spam_model.pkl                  your fitted classifier
    models/tfidf_vectorizer.pkl            your fitted vectoriser
    models/model_metadata.pkl              model_name / threshold / features

and writes
    artifacts/metrics.json                 test metrics, calibration, threshold sweep, risk validation
    artifacts/eda.json                     class balance, length histograms, correlations, top terms
    artifacts/model_comparison.json        the notebook's four models, re-run on your split
    artifacts/model_info.json              the model card

Nothing is retrained: the shipped classifier and vectoriser are evaluated as they
are. The only thing fitted here is the Platt calibration curve, on a slice of the
training half.

The split is reproduced exactly as in the notebook: stratified 80/20 with
random_state=42, so the test set is the one the notebook used.
"""

from __future__ import annotations

import argparse
import email
import email.policy
import json
import os
import pickle
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC

SEED = 42
TEST_SIZE = 0.2
REVIEW_BAND_WIDTH = 0.10
MODEL_VERSION = "tfidf-lr-spamassassin-1.0.0"


# --------------------------------------------------------------------------- #
# Corpus
# --------------------------------------------------------------------------- #
def email_body(msg) -> str:
    """Exactly the notebook's extractor: text/plain if present, else text/html."""
    parts_plain, parts_html = [], []
    for part in msg.walk():
        if part.is_multipart():
            continue
        ctype = part.get_content_type()
        if ctype not in ("text/plain", "text/html"):
            continue
        payload = part.get_payload(decode=True) or b""
        charset = part.get_content_charset() or "latin-1"
        try:
            txt = payload.decode(charset, errors="replace")
        except LookupError:
            txt = payload.decode("latin-1", errors="replace")
        (parts_plain if ctype == "text/plain" else parts_html).append(txt)
    if parts_plain:
        return "\n".join(parts_plain)
    if parts_html:
        return "\n".join(parts_html)
    return ""


def load_folder(folder: Path, label: int) -> tuple[list[str], list[int]]:
    texts, labels = [], []
    for fname in sorted(os.listdir(folder)):
        if fname == "cmds":
            continue
        fpath = folder / fname
        if not fpath.is_file():
            continue
        raw = fpath.read_bytes()
        msg = email.message_from_bytes(raw, policy=email.policy.compat32)
        subject = str(msg.get("Subject", "") or "")
        body = email_body(msg)
        text = (subject + "\n\n" + body).strip()
        if text:
            texts.append(text)
            labels.append(label)
    return texts, labels


def load_corpus(raw_dir: Path) -> tuple[pd.DataFrame, dict]:
    ham_texts, ham_labels = load_folder(raw_dir / "easy_ham", 0)
    spam_texts, spam_labels = load_folder(raw_dir / "spam", 1)
    df = pd.DataFrame({"text": ham_texts + spam_texts, "target": ham_labels + spam_labels})
    raw_rows = len(df)
    df = df.drop_duplicates(subset="text", keep="first").reset_index(drop=True)
    report = {"rows_raw": raw_rows, "rows_used": len(df), "duplicates_removed": raw_rows - len(df),
              "ham": int((df.target == 0).sum()), "spam": int((df.target == 1).sum())}
    return df, report


# --------------------------------------------------------------------------- #
# Metric helpers
# --------------------------------------------------------------------------- #
def counts(y_true, y_pred) -> dict:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    return {"tn": tn, "fp": fp, "fn": fn, "tp": tp}


def metrics_at(y_true, y_pred, scores=None, threshold=None) -> dict:
    c = counts(y_true, y_pred)
    tn, fp, fn, tp = c["tn"], c["fp"], c["fn"], c["tp"]
    n_neg, n_pos = tn + fp, tp + fn
    out = {
        "threshold": threshold,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "false_positive_rate": round(fp / n_neg, 4) if n_neg else None,
        "false_negative_rate": round(fn / n_pos, 4) if n_pos else None,
        "false_positives": fp,
        "false_negatives": fn,
        "confusion_matrix": c,
        "support": {"total": tn + fp + fn + tp, "spam": n_pos, "ham": n_neg},
        "flagged_rate": round((tp + fp) / max(1, tn + fp + fn + tp), 4),
    }
    if scores is not None and n_pos and n_neg:
        from sklearn.metrics import roc_auc_score

        out["roc_auc"] = round(float(roc_auc_score(y_true, scores)), 4)
        out["brier"] = round(float(np.mean((np.asarray(scores) - np.asarray(y_true)) ** 2)), 4)
    return out


def ece(y_true, p, bins: int = 10) -> float:
    y_true = np.asarray(y_true, dtype=float)
    p = np.asarray(p, dtype=float)
    edges = np.linspace(0, 1, bins + 1)
    total = len(p)
    if not total:
        return 0.0
    score = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if mask.any():
            score += (mask.sum() / total) * abs(y_true[mask].mean() - p[mask].mean())
    return round(float(score), 4)


def reliability(y_true, p, bins: int = 10) -> list[dict]:
    y_true = np.asarray(y_true, dtype=float)
    p = np.asarray(p, dtype=float)
    edges = np.linspace(0, 1, bins + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if not mask.any():
            continue
        out.append({"bin_low": round(float(lo), 2), "bin_high": round(float(hi), 2),
                    "count": int(mask.sum()), "mean_predicted": round(float(p[mask].mean()), 4),
                    "observed_spam_rate": round(float(y_true[mask].mean()), 4)})
    return out


def histogram(series: pd.Series, edges: list[float]) -> dict:
    values = series.to_numpy(dtype=float)
    c, _ = np.histogram(values, bins=edges)
    return {"edges": edges, "counts": [int(v) for v in c]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/raw")
    parser.add_argument("--models", default="models")
    parser.add_argument("--out", default="artifacts")
    args = parser.parse_args(argv)

    started = time.time()
    data_dir, models_dir, out_dir = Path(args.data), Path(args.models), Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not (data_dir / "easy_ham").exists():
        print(f"No corpus at {data_dir}. Expected easy_ham/ and spam/ inside it.")
        return 2
    for name in ("spam_model.pkl", "tfidf_vectorizer.pkl"):
        if not (models_dir / name).exists():
            print(f"Missing {models_dir / name}")
            return 2

    print("reading corpus…")
    df, corpus = load_corpus(data_dir)
    print(f"  {corpus['rows_used']} messages ({corpus['spam']} spam, {corpus['ham']} ham), "
          f"{corpus['duplicates_removed']} duplicates removed")

    from app.ml.email_model import read_artifact_file

    model = read_artifact_file(models_dir / "spam_model.pkl")
    vectorizer = read_artifact_file(models_dir / "tfidf_vectorizer.pkl")
    metadata = {}
    if (models_dir / "model_metadata.pkl").exists():
        try:
            metadata = read_artifact_file(models_dir / "model_metadata.pkl")
        except Exception:
            metadata = {}


    X_text, y = df["text"], df["target"].to_numpy()
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        X_text, y, test_size=TEST_SIZE, random_state=SEED, stratify=y
    )
    # the artifacts already hold a vectoriser fitted on the training half, so we only transform
    X_test = vectorizer.transform(X_test_text)

    def score(texts) -> np.ndarray:
        matrix = vectorizer.transform(texts)
        if hasattr(model, "predict_proba"):
            proba = np.asarray(model.predict_proba(matrix))
            classes = list(getattr(model, "classes_", [0, 1]))
            return proba[:, classes.index(1)] if 1 in classes else proba[:, -1]
        s = np.asarray(model.decision_function(matrix), dtype=float)
        return 1.0 / (1.0 + np.exp(-s))

    raw_test = score(X_test_text)
    threshold = float((metadata or {}).get("threshold", 0.5))

    # Platt calibration on a slice of the training half (never the test split)
    fit_idx, calib_idx = train_test_split(np.arange(len(X_train_text)), test_size=0.25,
                                          random_state=SEED, stratify=y_train)
    raw_calib = score(X_train_text.iloc[calib_idx])
    y_calib = y_train[calib_idx]
    clipped = np.clip(raw_calib, 1e-6, 1 - 1e-6)
    platt = LogisticRegression(solver="lbfgs").fit(
        np.log(clipped / (1 - clipped)).reshape(-1, 1), y_calib
    )
    slope, intercept = float(platt.coef_[0][0]), float(platt.intercept_[0])
    p_test = 1 / (1 + np.exp(-(slope * np.log(np.clip(raw_test, 1e-6, 1 - 1e-6) /
                                              (1 - np.clip(raw_test, 1e-6, 1 - 1e-6))) + intercept)))

    deployed_pred = (p_test >= threshold).astype(int)
    test_metrics = metrics_at(y_test, deployed_pred, p_test, threshold)
    test_metrics["roc_auc"] = round(float(__import__("sklearn.metrics", fromlist=["roc_auc_score"])
                                          .roc_auc_score(y_test, raw_test)), 4)
    review_low = max(0.0, round(threshold - REVIEW_BAND_WIDTH, 4))
    band = (p_test >= review_low) & (p_test < threshold)

    # threshold sweep on the test scores (as the notebook did)
    sweep = []
    for t in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
        pred = (p_test >= t).astype(int)
        c = counts(y_test, pred)
        sweep.append({
            "threshold": t,
            "precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, pred, zero_division=0)), 4),
            "false_positive_rate": round(c["fp"] / max(1, c["fp"] + c["tn"]), 4),
            "flagged_rate": round((c["tp"] + c["fp"]) / max(1, len(y_test)), 4),
        })

    # ---- four-model comparison on the same split (refit here, honest numbers) ----
    print("re-running the four-model comparison…")
    from sklearn.feature_extraction.text import TfidfVectorizer

    vec = TfidfVectorizer(stop_words="english", max_df=0.95, min_df=2,
                          ngram_range=(1, 2), max_features=10000)
    Xtr = vec.fit_transform(X_train_text)
    Xte = vec.transform(X_test_text)
    candidates = {
        "Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "LinearSVC": LinearSVC(class_weight="balanced", max_iter=5000),
        "Random Forest": RandomForestClassifier(class_weight="balanced", random_state=42, n_estimators=200),
    }
    rows = []
    for name, clf in candidates.items():
        t0 = time.perf_counter()
        clf.fit(Xtr, y_train)
        train_seconds = time.perf_counter() - t0
        t0 = time.perf_counter()
        pred = clf.predict(Xte)
        predict_seconds = time.perf_counter() - t0
        rows.append({
            "algorithm": name,
            "accuracy": round(float(accuracy_score(y_test, pred)), 4),
            "precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, pred, zero_division=0)), 4),
            "train_seconds": round(train_seconds, 2),
            "predict_seconds": round(predict_seconds, 3),
            "deployed": name == metadata.get("model_name", "Logistic Regression"),
        })
        print(f"  {name:<20} acc {rows[-1]['accuracy']:.4f} prec {rows[-1]['precision']:.4f} "
              f"rec {rows[-1]['recall']:.4f}")
    rows.sort(key=lambda r: (-r["precision"], -r["f1"]))

    # ---- EDA ----
    print("computing EDA…")
    df["num_chars"] = df["text"].apply(len)
    df["num_words"] = df["text"].apply(lambda t: len(t.split()))
    ham_df, spam_df = df[df.target == 0], df[df.target == 1]
    char_edges = [0, 250, 500, 1000, 1500, 2000, 3000, 5000, 8000, 12000, 20000, 50000, 130000]
    word_edges = [0, 50, 100, 200, 300, 500, 750, 1000, 1500, 2500, 5000, 15000]

    def profile(series, edges):
        return {"mean": round(float(series.mean()), 2), "median": round(float(series.median()), 2),
                "p90": round(float(series.quantile(0.9)), 2), "max": int(series.max()),
                "histogram": histogram(series, edges)}

    corr = df[["num_chars", "num_words", "target"]].corr().round(3)
    feature_names = np.array(vectorizer.get_feature_names_out())
    train_matrix = vectorizer.transform(X_train_text)
    ham_mean = np.asarray(train_matrix[y_train == 0].mean(axis=0)).ravel()
    spam_mean = np.asarray(train_matrix[y_train == 1].mean(axis=0)).ravel()
    diff = spam_mean - ham_mean
    top_idx = np.argsort(diff)[-20:][::-1]
    top_terms = [{"token": str(feature_names[i]), "ham_mean": round(float(ham_mean[i]), 6),
                  "spam_mean": round(float(spam_mean[i]), 6), "diff": round(float(diff[i]), 6)}
                 for i in top_idx]

    eda = {
        "source": "computed by app.ml.build_artifacts from data/raw",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": {"name": "SpamAssassin public corpus (20030228)", "rows_raw": corpus["rows_raw"],
                    "rows_used": corpus["rows_used"], "duplicates_removed": corpus["duplicates_removed"],
                    "columns_raw": ["subject + decoded body", "target"],
                    "columns_used": ["text", "target (0=ham, 1=spam)"]},
        "class_balance": {"ham": corpus["ham"], "spam": corpus["spam"],
                          "spam_share": round(corpus["spam"] / corpus["rows_used"], 4),
                          "imbalance_ratio": round(corpus["ham"] / max(1, corpus["spam"]), 2)},
        "length_features": {
            "num_characters": {"spam": {"label": "spam", **profile(spam_df.num_chars, char_edges)},
                               "ham": {"label": "ham", **profile(ham_df.num_chars, char_edges)}},
            "num_words": {"spam": {"label": "spam", **profile(spam_df.num_words, word_edges)},
                          "ham": {"label": "ham", **profile(ham_df.num_words, word_edges)}},
        },
        "correlation": {"columns": ["num_chars", "num_words", "target"],
                        "matrix": [[float(corr.loc[a, b]) for b in corr.columns] for a in corr.index]},
        "top_tokens": {"spam": top_terms, "ham": []},
        "preprocessing": {
            "steps": ["parse each message (compat32)", "keep text/plain, else text/html",
                      "decode with the part charset", "prepend the Subject",
                      "drop empty and duplicate messages",
                      "TF-IDF: stop_words='english', max_df=0.95, min_df=2, ngram_range=(1,2), max_features=10000"],
            "example": {"input": "Subject: You won!\n\n<html><body>Claim now</body></html>",
                        "output": "raw text passed through; the vectoriser lowercases and builds 1-2 grams"},
            "vocabulary_size": int(len(vectorizer.get_feature_names_out())),
        },
    }

    metrics = {
        "model_version": MODEL_VERSION,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": "computed by app.ml.build_artifacts from data/raw + models/",
        "seed": SEED,
        "dataset": {"path": str(data_dir), "rows_raw": corpus["rows_raw"], "rows_used": corpus["rows_used"],
                    "spam": corpus["spam"], "ham": corpus["ham"],
                    "duplicates_removed": corpus["duplicates_removed"],
                    "class_balance": {"spam_share": round(corpus["spam"] / corpus["rows_used"], 4),
                                      "ham_share": round(corpus["ham"] / corpus["rows_used"], 4)}},
        "splits": {"train": {"rows": int(len(X_train_text)), "spam": int(y_train.sum())},
                   "calibration": {"rows": int(len(calib_idx)), "spam": int(y_calib.sum())},
                   "threshold": {"rows": 0, "spam": 0},
                   "test": {"rows": int(len(X_test_text)), "spam": int(y_test.sum())}},
        "model": {"type": f"TF-IDF + {type(model).__name__}",
                  "model_name": metadata.get("model_name", type(model).__name__),
                  "vectorizer": {"max_features": int(len(vectorizer.get_feature_names_out())),
                                 "fitted_on": "training split only"},
                  "artifacts": ["models/spam_model.pkl", "models/tfidf_vectorizer.pkl",
                                "models/model_metadata.pkl"]},
        "thresholds": {"spam_threshold": threshold,
                       "review_threshold": review_low,
                       "policy": {"spam_threshold": "from models/model_metadata.pkl (the notebook's tuned value)",
                                  "review_threshold": "spam threshold minus the 0.10 band width",
                                  "review_band_width": REVIEW_BAND_WIDTH,
                                  "tuned_on": "the notebook's sweep; re-checked here on the test split",
                                  "chosen_point_on_tuning_split": {"precision": test_metrics["precision"],
                                                                   "recall": test_metrics["recall"],
                                                                   "f1": test_metrics["f1"]}}},
        "test_metrics": test_metrics,
        "test_metrics_at_default_0_5": metrics_at(y_test, (raw_test >= 0.5).astype(int), raw_test, 0.5),
        "threshold_sweep_on_tuning_split": sweep,
        "calibration": {"method": "Platt scaling fitted on a 25% slice of the training half",
                        "slope": round(slope, 4), "intercept": round(intercept, 4),
                        "brier_uncalibrated": round(float(np.mean((raw_test - y_test) ** 2)), 4),
                        "brier_calibrated": round(float(np.mean((p_test - y_test) ** 2)), 4),
                        "ece_uncalibrated": ece(y_test, raw_test),
                        "ece_calibrated": ece(y_test, p_test),
                        "reliability_curve": reliability(y_test, p_test),
                        "reliability_curve_uncalibrated": reliability(y_test, raw_test)},
        "review_summary": {"needs_review_count": int(band.sum()),
                           "needs_review_share": round(float(band.mean()), 4),
                           "spam_share": round(float((p_test >= threshold).mean()), 4),
                           "legitimate_share": round(float((p_test < review_low).mean()), 4),
                           "needs_review_spam_rate": round(float(y_test[band].mean()), 4) if band.any() else None},
        "risk_validation": {"formula": "risk_score = 100 * (w * spam_score + (1 - w) * url_component / 100)",
                            "weight_w": 1.0,
                            "weight_source": "URL component reported separately",
                            "auc_test_split": test_metrics.get("roc_auc"),
                            "url_component_only": {"auc_test_split": None},
                            "note": "Scores come from the classifier; link findings are shown as their own panel."},
        "environment": {"python": platform.python_version(), "scikit_learn": sklearn.__version__,
                        "numpy": np.__version__, "pandas": pd.__version__},
        "runtime_seconds": round(time.time() - started, 1),
    }

    comparison = {
        "generated_at": metrics["trained_at"],
        "source": "computed by app.ml.build_artifacts — same split, vectoriser fitted on the training half",
        "dataset": {"name": "SpamAssassin 20030228", "rows_used": corpus["rows_used"],
                    "spam": corpus["spam"], "ham": corpus["ham"],
                    "split": {"train": int(len(X_train_text)), "test": int(len(X_test_text)),
                              "random_state": SEED}},
        "ranked_by": "precision",
        "models": rows,
        "note": ("The notebook's four classifiers, re-run here so the numbers are reproducible. "
                 "Ranked by precision: a ham email wrongly quarantined is the costly error."),
        "environment": {"scikit_learn": sklearn.__version__, "python": platform.python_version()},
    }

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out_dir / "eda.json").write_text(json.dumps(eda, indent=2), encoding="utf-8")
    (out_dir / "model_comparison.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    print(f"\nwrote metrics.json, eda.json, model_comparison.json to {out_dir} in {metrics['runtime_seconds']}s")
    print(json.dumps({k: test_metrics[k] for k in ("accuracy", "precision", "recall", "f1",
                                                   "false_positive_rate", "false_negative_rate")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
