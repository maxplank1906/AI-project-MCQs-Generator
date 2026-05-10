"""Train traditional models for Model A (Answer Verifier).

Creates `AnswerVerifier` class that trains a LogisticRegression and an SVC.
Loads processed feature matrices from `data/processed/` and saves models
to `models/model_a/traditional/`.
"""
from __future__ import annotations

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from sklearn.decomposition import TruncatedSVD
import matplotlib.pyplot as plt
import spacy
from typing import List, Tuple, Optional
from src.preprocessing import build_ohe_features, compute_cosine_features, preprocess_text


class AnswerVerifier:
    def __init__(self, logreg_kwargs: dict | None = None, svc_kwargs: dict | None = None):
        logreg_kwargs = logreg_kwargs or {"solver": "liblinear", "random_state": 42}
        svc_kwargs = svc_kwargs or {"probability": True, "kernel": "linear", "random_state": 42}
        self.logreg = LogisticRegression(**logreg_kwargs)
        self.svc = SVC(**svc_kwargs)

    def train(self, X_train, y_train):
        """Fit both models on the provided data."""
        # Accept sparse or dense
        self.logreg.fit(X_train, y_train)
        self.svc.fit(X_train, y_train)

    def predict(self, X):
        """Return predictions (class labels) from both models as a dict."""
        preds = {
            "logreg": self.logreg.predict(X),
            "svc": self.svc.predict(X),
        }
        return preds

    def evaluate(self, X_test, y_test):
        """Print Accuracy, F1, and Confusion Matrix for both models."""
        preds = self.predict(X_test)
        for name, y_pred in preds.items():
            acc = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            cm = confusion_matrix(y_test, y_pred)
            print(f"Model: {name}")
            print(f"  Accuracy: {acc:.4f}")
            print(f"  F1-score: {f1:.4f}")
            print(f"  Confusion matrix:\n{cm}")


def _load_processed(processed_dir: Path = Path("data/processed")):
    """Load X_train (npz), y_train (npy), and optionally val/test if present."""
    X_train_path = processed_dir / "X_train.npz"
    X_val_path = processed_dir / "X_val.npz"
    X_test_path = processed_dir / "X_test.npz"
    y_train_path = processed_dir / "y_train.npy"
    y_val_path = processed_dir / "y_val.npy"
    y_test_path = processed_dir / "y_test.npy"

    if not X_train_path.exists() or not y_train_path.exists():
        raise FileNotFoundError(f"Processed training files not found in {processed_dir}")

    X_train = sparse.load_npz(str(X_train_path))
    y_train = np.load(y_train_path)

    X_val = sparse.load_npz(str(X_val_path)) if X_val_path.exists() else None
    X_test = sparse.load_npz(str(X_test_path)) if X_test_path.exists() else None
    y_val = np.load(y_val_path) if y_val_path.exists() else None
    y_test = np.load(y_test_path) if y_test_path.exists() else None

    return (X_train, y_train, X_val, y_val, X_test, y_test)


def main():
    processed_dir = Path("data/processed")
    model_dir = Path("models") / "model_a" / "traditional"
    model_dir.mkdir(parents=True, exist_ok=True)

    X_train, y_train, X_val, y_val, X_test, y_test = _load_processed(processed_dir)

    av = AnswerVerifier()
    print("Training models...")
    av.train(X_train, y_train)

    print("Evaluating on validation set (if available):")
    if X_val is not None and y_val is not None:
        av.evaluate(X_val, y_val)
    else:
        print("  No validation set found; skipping.")

    print("Evaluating on test set (if available):")
    if X_test is not None and y_test is not None:
        av.evaluate(X_test, y_test)
    else:
        print("  No test set found; skipping.")

    # Save both models
    joblib.dump(av.logreg, model_dir / "logreg_model.pkl")
    joblib.dump(av.svc, model_dir / "svc_model.pkl")
    print(f"Saved models to {model_dir}")
    # Attempt to also train a question-type classifier (who/what/where/when/why)
    try:
        train_question_classifier(processed_dir=processed_dir, model_dir=model_dir)
    except Exception as exc:  # pragma: no cover - best-effort
        print("Skipping question classifier training:", exc)


if __name__ == "__main__":
    main()


def _extract_wh_label(question: str) -> str | None:
    """Extract leading Wh-word label from a question string.

    Returns one of 'who','what','where','when','why' or None if not found.
    """
    if question is None:
        return None
    q = str(question).strip().lower()
    import re

    m = re.search(r"\b(who|what|where|when|why)\b", q)
    return m.group(1) if m else None


class QuestionClassifier:
    """Classify question type (who/what/where/when/why) using MultinomialNB.

    Usage:
        qc = QuestionClassifier()
        qc.train(X_train_texts, y_train)
        qc.evaluate(X_test_texts, y_test)
        qc.save(model_path)
    """

    def __init__(self, nb_kwargs: dict | None = None, vec: CountVectorizer | None = None):
        nb_kwargs = nb_kwargs or {}
        self.clf = MultinomialNB(**nb_kwargs)
        self.vectorizer = vec or CountVectorizer()

    def train(self, texts, labels):
        X = self.vectorizer.fit_transform(texts)
        self.clf.fit(X, labels)

    def predict(self, texts):
        X = self.vectorizer.transform(texts)
        return self.clf.predict(X)

    def evaluate(self, texts, labels):
        preds = self.predict(texts)
        acc = accuracy_score(labels, preds)
        f1 = f1_score(labels, preds, average="macro")
        cm = confusion_matrix(labels, preds, labels=sorted(list(set(labels))))
        print("QuestionClassifier evaluation:")
        print(f"  Accuracy: {acc:.4f}")
        print(f"  F1 (macro): {f1:.4f}")
        print("  Confusion matrix:\n", cm)

    def save(self, model_path: Path):
        model_path = Path(model_path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.clf, str(model_path))
        joblib.dump(self.vectorizer, str(model_path.parent / (model_path.stem + "_vectorizer.pkl")))


def train_question_classifier(processed_dir: Path = Path("data/processed"), model_dir: Path = Path("models") / "model_a" / "traditional"):
    """Load data/processed train split, train question-type classifier, evaluate and save."""
    train_pkl = processed_dir / "train_df.pkl"
    val_pkl = processed_dir / "val_df.pkl"
    test_pkl = processed_dir / "test_df.pkl"

    if train_pkl.exists():
        df_train = pd.read_pickle(train_pkl)
    else:
        # fallback to raw CSV
        raw = Path("data/raw/train.csv")
        if not raw.exists():
            raise FileNotFoundError("No train data found for question classifier")
        df_train = pd.read_csv(raw)

    df_train = df_train.dropna(subset=["question"]) if "question" in df_train.columns else df_train
    df_train["q_wh"] = df_train["question"].map(_extract_wh_label)
    df_train = df_train.dropna(subset=["q_wh"]).reset_index(drop=True)

    texts_train = df_train["question"].astype(str).tolist()
    labels_train = df_train["q_wh"].astype(str).tolist()

    qc = QuestionClassifier()
    qc.train(texts_train, labels_train)

    # evaluate on val/test if available
    if val_pkl.exists():
        df_val = pd.read_pickle(val_pkl)
        df_val = df_val.dropna(subset=["question"]) if "question" in df_val.columns else df_val
        df_val["q_wh"] = df_val["question"].map(_extract_wh_label)
        df_val = df_val.dropna(subset=["q_wh"]).reset_index(drop=True)
        qc.evaluate(df_val["question"].astype(str).tolist(), df_val["q_wh"].astype(str).tolist())

    if test_pkl.exists():
        df_test = pd.read_pickle(test_pkl)
        df_test = df_test.dropna(subset=["question"]) if "question" in df_test.columns else df_test
        df_test["q_wh"] = df_test["question"].map(_extract_wh_label)
        df_test = df_test.dropna(subset=["q_wh"]).reset_index(drop=True)
        qc.evaluate(df_test["question"].astype(str).tolist(), df_test["q_wh"].astype(str).tolist())

    # save
    model_dir.mkdir(parents=True, exist_ok=True)
    qc.save(model_dir / "nb_classifier.pkl")
    print(f"Saved question classifier and vectorizer to {model_dir}")


def generate_questions(article_text: str, num_q: int = 5) -> List[Tuple[str, float]]:
    """Generate candidate questions from `article_text` and score them with the trained SVM.

    Steps:
    - Use spaCy to split the article into sentences and POS-tag tokens.
    - For each sentence, for each noun token, create a candidate question by replacing the noun with '___'.
    - Build features for each candidate using `build_ohe_features` and `compute_cosine_features` (loads saved encoder/vectorizer).
    - Score candidates using the saved SVM model probability for the positive class.
    - Return top `num_q` (question, score) sorted by score descending.
    """
    model_dir = Path("models") / "model_a" / "traditional"
    svc_path = model_dir / "svc_model.pkl"
    encoder_path = model_dir / "ohe_encoder.pkl"
    vectorizer_path = model_dir / "count_vectorizer.pkl"

    if not svc_path.exists():
        raise FileNotFoundError(f"SVM model not found at {svc_path}; run training first.")
    if not encoder_path.exists() or not vectorizer_path.exists():
        raise FileNotFoundError("Required encoder/vectorizer not found; run preprocessing first.")

    svc = joblib.load(svc_path)
    encoder = joblib.load(encoder_path)
    vectorizer = joblib.load(vectorizer_path)

    # load spaCy model (prefer md for vectors)
    try:
        nlp = spacy.load("en_core_web_md")
    except Exception:
        try:
            nlp = spacy.load("en_core_web_sm")
        except Exception:
            # fallback: blank English model
            nlp = spacy.blank("en")

    doc = nlp(article_text)
    candidates = []
    rows = []

    for sent in doc.sents:
        sent_text = sent.text.strip()
        sent_doc = nlp(sent_text)
        for token in sent_doc:
            if token.pos_ in ("NOUN", "PROPN") and not token.is_stop and token.is_alpha:
                # create a question by replacing the noun with blank
                start = token.idx - sent.start_char
                end = start + len(token.text)
                q = sent_text[:start] + "___" + sent_text[end:]
                q = q.strip()
                if not q.endswith("?"):
                    q = q + "?"
                # store candidate (question, original noun)
                candidates.append((q, token.text))

    if not candidates:
        return []

    # Build a DataFrame suitable for build_ohe_features/compute_cosine_features
    import pandas as pd

    df_cand = pd.DataFrame(
        [
            {"article": article_text, "question": q, "option": noun}
            for q, noun in candidates
        ]
    )

    # Build OHE features using existing encoder
    X_ohe, _, _ = build_ohe_features(df_cand, encoder=encoder, fit=False)
    sims, _ = compute_cosine_features(df_cand, vectorizer=vectorizer, fit=False)
    X = sparse.hstack([X_ohe, sparse.csr_matrix(sims.reshape(-1, 1))], format="csr")

    # Score with SVM: use predict_proba if available, otherwise decision_function
    scores = None
    if hasattr(svc, "predict_proba"):
        try:
            probs = svc.predict_proba(X)
            # assume positive class is index 1
            scores = probs[:, 1]
        except Exception:
            scores = svc.decision_function(X)
    else:
        scores = svc.decision_function(X)

    results = list(zip([q for q, _ in candidates], scores.tolist()))
    results_sorted = sorted(results, key=lambda x: x[1], reverse=True)
    return results_sorted[:num_q]


def run_kmeans_clustering(X_train=None, y_train=None, n_clusters: int = 4, processed_dir: Path = Path("data/processed"), model_dir: Path = Path("models") / "model_a" / "traditional"):
    """Run KMeans on OHE features, compute purity & silhouette, plot 2D PCA, and save model/labels.

    Returns a dict with metrics.
    """
    # load data if not provided
    if X_train is None or y_train is None:
        X_train, y_train, _, _, _, _ = _load_processed(processed_dir)

    # fit kmeans
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    kmeans.fit(X_train)
    cluster_labels = kmeans.labels_

    # purity score
    import numpy as _np

    total = len(cluster_labels)
    purity_count = 0
    for c in range(n_clusters):
        idx = _np.where(cluster_labels == c)[0]
        if idx.size == 0:
            continue
        true_labels = _np.array(y_train)[idx]
        # majority
        vals, counts = _np.unique(true_labels, return_counts=True)
        purity_count += counts.max()
    purity = float(purity_count) / float(total) if total > 0 else 0.0

    # silhouette score (may need dense sample)
    sil = None
    try:
        sil = float(silhouette_score(X_train, cluster_labels))
    except Exception:
        # fallback: sample up to 5000 rows and compute with dense
        try:
            n_sample = min(5000, X_train.shape[0])
            if hasattr(X_train, "toarray"):
                Xs = X_train[:n_sample].toarray()
            else:
                Xs = X_train[:n_sample]
            sil = float(silhouette_score(Xs, cluster_labels[:n_sample]))
        except Exception:
            sil = float('nan')

    # supervised LR accuracy for comparison
    lr_acc = None
    lr_path = model_dir / "logreg_model.pkl"
    if lr_path.exists():
        try:
            lr = joblib.load(lr_path)
            y_pred = lr.predict(X_train)
            from sklearn.metrics import accuracy_score as _acc

            lr_acc = float(_acc(y_train, y_pred))
        except Exception:
            lr_acc = None

    # 2D projection (PCA or TruncatedSVD for sparse)
    proj = None
    try:
        if hasattr(X_train, "toarray") or sparse.issparse(X_train):
            svd = TruncatedSVD(n_components=2, random_state=42)
            proj = svd.fit_transform(X_train)
        else:
            pca = PCA(n_components=2, random_state=42)
            proj = pca.fit_transform(X_train)
    except Exception:
        proj = None

    if proj is not None:
        plt.figure(figsize=(8, 6))
        scatter = plt.scatter(proj[:, 0], proj[:, 1], c=cluster_labels, cmap='tab10', s=8)
        plt.title(f'KMeans clusters (k={n_clusters}) projected to 2D')
        plt.xlabel('PC1')
        plt.ylabel('PC2')
        plt.colorbar(scatter, ticks=range(n_clusters))
        model_dir.mkdir(parents=True, exist_ok=True)
        plt.tight_layout()
        out_png = model_dir / f'kmeans_pca_k{n_clusters}.png'
        plt.savefig(out_png, dpi=150)
        plt.close()

    # Save kmeans and labels
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(kmeans, model_dir / 'kmeans.pkl')
    # labels -> processed dir
    _np.save(processed_dir / 'kmeans_labels.npy', cluster_labels)

    # print comparison table
    import pandas as pd

    table = pd.DataFrame({
        'Metric': ['Clustering Purity', 'Silhouette Score', 'LR Accuracy'],
        'Value': [purity, sil, lr_acc if lr_acc is not None else float('nan')],
    })
    print(table.to_string(index=False))

    return {'purity': purity, 'silhouette': sil, 'lr_accuracy': lr_acc, 'kmeans_model': str(model_dir / 'kmeans.pkl'), 'labels_file': str(processed_dir / 'kmeans_labels.npy')}


def ensemble_predict(X, models_list: List[object], y_true: Optional[np.ndarray] = None, weights: Optional[List[float]] = None, processed_dir: Path = Path("data/processed"), model_dir: Path = Path("models") / "model_a" / "traditional") -> dict:
    """Perform soft-voting ensemble of provided models using predict_proba.

    - `models_list`: list of fitted model objects (e.g., [logreg, svc, nb])
    - `y_true`: optional true labels array. If not provided, will attempt to load y_test from processed data.
    - `weights`: optional list of weights matching models_list; defaults to uniform.

    Returns a dict with individual and ensemble metrics and saves ensemble config to disk.
    """
    # determine weights
    n = len(models_list)
    if weights is None:
        weights = [1.0] * n
    if len(weights) != n:
        raise ValueError("weights must match number of models")

    total_weight = float(sum(weights))

    # ensure y_true exists
    if y_true is None:
        try:
            _, _, _, _, _, y_test = _load_processed(processed_dir)
            if y_test is not None:
                y_true = y_test
            else:
                # fallback to train labels
                X_train, y_train, _, _, _, _ = _load_processed(processed_dir)
                y_true = y_train
        except Exception:
            raise ValueError("y_true not provided and unable to load processed labels from disk")

    # collect per-model metrics and probabilities
    probs_list = []
    model_names = []
    metrics = []
    for i, m in enumerate(models_list):
        name = getattr(m, "__class__", None)
        name = name.__name__ if name is not None else f"model_{i}"
        model_names.append(name)

        # get predicted labels for metrics
        try:
            y_pred = m.predict(X)
        except Exception:
            # try predict via predict_proba threshold
            if hasattr(m, "predict_proba"):
                y_pred = (m.predict_proba(X)[:, 1] >= 0.5).astype(int)
            else:
                raise

        acc = accuracy_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred)
        metrics.append({"model": name, "accuracy": acc, "f1": f1})

        # get positive-class probabilities
        if hasattr(m, "predict_proba"):
            try:
                p = m.predict_proba(X)
                if p.shape[1] == 2:
                    probs_list.append(p[:, 1] * weights[i])
                else:
                    # multiclass: convert to probability of most common label (best-effort)
                    probs_list.append((p.max(axis=1)) * weights[i])
            except Exception:
                # fallback to decision_function
                if hasattr(m, "decision_function"):
                    df = m.decision_function(X)
                    probs_list.append(df * weights[i])
                else:
                    probs_list.append((y_pred.astype(float)) * weights[i])
        else:
            # use decision_function or hard predictions
            if hasattr(m, "decision_function"):
                df = m.decision_function(X)
                probs_list.append(df * weights[i])
            else:
                probs_list.append((y_pred.astype(float)) * weights[i])

    # average probabilities
    avg_scores = sum(probs_list) / total_weight
    # if avg_scores is decision_function scale, try to map to [0,1] via sigmoid
    import numpy as _np

    if _np.any((avg_scores < 0) | (avg_scores > 1)):
        # convert via sigmoid
        def _sigmoid(x):
            return 1.0 / (1.0 + _np.exp(-_np.array(x)))

        avg_probs = _sigmoid(avg_scores)
    else:
        avg_probs = _np.array(avg_scores)

    ensemble_pred = (avg_probs >= 0.5).astype(int)

    # compute ensemble metrics
    ens_acc = accuracy_score(y_true, ensemble_pred)
    ens_f1 = f1_score(y_true, ensemble_pred)
    metrics.append({"model": "ensemble", "accuracy": ens_acc, "f1": ens_f1})

    # print comparison table
    try:
        import pandas as _pd

        df_metrics = _pd.DataFrame(metrics)
        print(df_metrics.to_string(index=False))
    except Exception:
        print(metrics)

    # save ensemble config
    ensemble_cfg = {"models": model_names, "weights": weights}
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(ensemble_cfg, model_dir / "ensemble_config.pkl")

    return {"metrics": metrics, "ensemble_config": str(model_dir / "ensemble_config.pkl")}