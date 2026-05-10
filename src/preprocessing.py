"""CLI preprocessing pipeline for RACE data."""

from __future__ import annotations

import argparse
import re
import string
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer

from .config import DEFAULT_CONFIG, ProjectConfig
from .data_loader import load_all_splits
from .utils import ensure_dir, save_json, set_random_seed, setup_logger, utc_timestamp

PUNCTUATION_PATTERN = re.compile(r"[^\w\s]")
WHITESPACE_PATTERN = re.compile(r"\s+")


def clean_text(text: object) -> str:
    """Normalize text with lowercase, punctuation removal, and whitespace cleanup."""
    if text is None:
        return ""

    cleaned = str(text).lower()
    cleaned = PUNCTUATION_PATTERN.sub(" ", cleaned)
    cleaned = WHITESPACE_PATTERN.sub(" ", cleaned).strip()
    return cleaned


def add_clean_columns(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """Add cleaned versions of text columns using the `clean_` prefix."""
    out = df.copy()
    for col in columns:
        out[f"clean_{col}"] = out[col].apply(clean_text)
    return out


def validate_verifier_input(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and remove rows with empty options or missing article/question.

    Rows are skipped (not included in output) if any required field is empty after cleaning.
    Returns cleaned dataframe and logs validation results.
    """
    initial_count = len(df)

    valid_rows = []
    skipped_count = 0

    for idx, row in df.iterrows():
        article = str(row.get("clean_article", "")).strip()
        question = str(row.get("clean_question", "")).strip()
        option_a = str(row.get("clean_A", "")).strip()
        option_b = str(row.get("clean_B", "")).strip()
        option_c = str(row.get("clean_C", "")).strip()
        option_d = str(row.get("clean_D", "")).strip()

        if article and question and option_a and option_b and option_c and option_d:
            valid_rows.append(idx)
        else:
            skipped_count += 1

    if skipped_count > 0:
        import logging
        logger = logging.getLogger("preprocessing")
        logger.warning(
            "Skipped %d rows with empty fields (%.1f%% of %d total)",
            skipped_count,
            100.0 * skipped_count / initial_count if initial_count > 0 else 0,
            initial_count,
        )

    return df.loc[valid_rows].reset_index(drop=True), {"initial_rows": initial_count, "skipped_rows": skipped_count}


def add_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Create derived columns required by Model A."""
    out = df.copy()
    out["verifier_input"] = (
        out["clean_article"]
        + " [SEP] "
        + out["clean_question"]
        + " [SEP] "
        + out["clean_A"]
        + " [SEP] "
        + out["clean_B"]
        + " [SEP] "
        + out["clean_C"]
        + " [SEP] "
        + out["clean_D"]
    )
    out["question_context"] = out["clean_article"] + " [SEP] " + out["clean_question"]
    return out


def preprocess_split(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Apply complete preprocessing transformations to one split and validate."""
    text_columns = ["article", "question", "A", "B", "C", "D"]
    out = add_clean_columns(df, text_columns)
    out = add_derived_columns(out)
    out, validation_stats = validate_verifier_input(out)
    return out, validation_stats


def load_and_split_race_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load only `data/raw/train.csv` and split into train/val/test (80/10/10).

    Uses `random_state=42` for reproducibility. Prints shapes and returns
    (train_df, val_df, test_df).
    """
    df = pd.read_csv("data/raw/train.csv")
    train_df, temp = train_test_split(df, test_size=0.2, random_state=42)
    val_df, test_df = train_test_split(temp, test_size=0.5, random_state=42)
    print("Train shape:", train_df.shape)
    print("Val shape:", val_df.shape)
    print("Test shape:", test_df.shape)
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


def preprocess_text(text: Optional[str]) -> str:
    """Lowercase, remove punctuation, and collapse whitespace from `text`.

    Uses `string.punctuation` for punctuation removal and strips extra spaces.
    """
    if text is None:
        return ""
    s = str(text).lower()
    table = str.maketrans("", "", string.punctuation)
    s = s.translate(table)
    # collapse whitespace
    s = " ".join(s.split())
    return s


def build_ohe_features(
    df: pd.DataFrame, encoder: Optional[MultiLabelBinarizer] = None, fit: bool = False
) -> Tuple[sparse.spmatrix, np.ndarray, MultiLabelBinarizer]:
    """Build token-level one-hot features using a MultiLabelBinarizer.

    - Concatenate article + question + option text into one string per row.
    - Tokenize on whitespace after `preprocess_text`.
    - If `fit=True`, fit the encoder on `df` and return the fitted encoder.
    - Returns (X_sparse, y_array, encoder)
    """
    # create a single textual field per row
    def _concat_row(row: pd.Series) -> str:
        parts = [row.get("article", ""), row.get("question", "")]
        # include option text if present (A/B/C/D) or a generic `option` field
        if "option" in row:
            parts.append(row["option"])
        else:
            for opt in ("A", "B", "C", "D"):
                if opt in row:
                    parts.append(str(row[opt]))
        return " ".join([str(p) for p in parts if p is not None])

    texts = df.apply(_concat_row, axis=1).astype(str).map(preprocess_text).tolist()
    token_lists = [t.split() for t in texts]

    if fit or encoder is None:
        encoder = MultiLabelBinarizer(sparse_output=True)
        X = encoder.fit_transform(token_lists)
    else:
        X = encoder.transform(token_lists)

    # infer labels from common column names
    y = None
    for col in ("label", "correct", "is_correct", "answer_is_correct"):
        if col in df.columns:
            y = df[col].astype(int).to_numpy()
            break
    if y is None:
        # fallback: if there's a column named "answer" containing the correct label
        if "answer" in df.columns and "label" in df.columns:
            y = df["label"].astype(int).to_numpy()
        else:
            # if no label column found, create zero array
            y = np.zeros(len(df), dtype=int)

    return sparse.csr_matrix(X), y, encoder


def compute_cosine_features(
    df: pd.DataFrame, vectorizer: Optional[CountVectorizer] = None, fit: bool = False
) -> Tuple[np.ndarray, CountVectorizer]:
    """Compute cosine similarity between article and option text per row.

    Returns (similarity_array, vectorizer). If `fit=True`, fits vectorizer on `df`.
    """
    articles = df["article"].astype(str).map(preprocess_text).tolist()

    # determine option text: prefer 'option' column, otherwise join A-D
    def _option_text(row: pd.Series) -> str:
        if "option" in row:
            return str(row["option"]) or ""
        opts = [str(row.get(k, "")) for k in ("A", "B", "C", "D")]
        return " ".join([o for o in opts if o])

    options = df.apply(_option_text, axis=1).astype(str).map(preprocess_text).tolist()

    if fit or vectorizer is None:
        vectorizer = CountVectorizer()
        A = vectorizer.fit_transform(articles)
        O = vectorizer.transform(options)
    else:
        A = vectorizer.transform(articles)
        O = vectorizer.transform(options)

    # compute cosine similarity row-wise
    sims = []
    for i in range(A.shape[0]):
        ai = A[i]
        oi = O[i]
        # cosine_similarity accepts 2D arrays
        s = 0.0
        try:
            s = float(cosine_similarity(ai, oi)[0, 0])
        except Exception:
            s = 0.0
        sims.append(s)

    return np.array(sims, dtype=float), vectorizer


def save_processed_split(df: pd.DataFrame, split_name: str, config: ProjectConfig) -> Path:
    """Save processed split to `data/processed/` and return output path."""
    ensure_dir(config.processed_data_dir)
    output_path = config.processed_data_dir / f"{split_name}_processed.csv"
    df.to_csv(output_path, index=False)
    return output_path


def build_report(
    config: ProjectConfig,
    load_report: Dict[str, Dict[str, object]],
    output_paths: Dict[str, Path],
    validation_stats: Dict[str, Dict[str, int]],
) -> Dict[str, object]:
    """Build JSON-serializable preprocessing report."""
    return {
        "generated_at_utc": utc_timestamp(),
        "random_seed": config.random_seed,
        "required_columns": config.required_columns,
        "answer_labels": config.answer_labels,
        "splits": {
            split: {
                **load_report[split],
                "output_file": str(output_paths[split]),
                "validation_stats": validation_stats.get(split, {}),
            }
            for split in load_report
        },
    }


def run_pipeline(config: ProjectConfig) -> Path:
    """Run full load-validate-preprocess-save pipeline and return report path."""
    logger = setup_logger()
    logger.info("Starting preprocessing pipeline")
    logger.info("Using random seed: %s", config.random_seed)
    set_random_seed(config.random_seed)

    ensure_dir(config.processed_data_dir)
    ensure_dir(config.reports_dir)

    splits, load_report = load_all_splits(config)
    output_paths: Dict[str, Path] = {}
    validation_stats: Dict[str, Dict[str, int]] = {}

    for split_name, split_df in splits.items():
        logger.info("Preprocessing split: %s (rows=%s)", split_name, len(split_df))
        processed, stats = preprocess_split(split_df)
        validation_stats[split_name] = stats
        output_path = save_processed_split(processed, split_name, config)
        output_paths[split_name] = output_path
        logger.info("Saved processed split: %s (rows after validation: %s)", output_path, len(processed))

    report_payload = build_report(config, load_report, output_paths, validation_stats)
    report_path = config.reports_dir / "preprocessing_report.json"
    save_json(report_path, report_payload)
    logger.info("Saved preprocessing report: %s", report_path)
    logger.info("Pipeline completed successfully")

    return report_path


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Run RACE preprocessing pipeline.")
    parser.add_argument("--seed", type=int, default=DEFAULT_CONFIG.random_seed, help="Random seed value.")
    parser.add_argument("--quick", action="store_true", help="Run quick preprocessing that loads data/raw/train.csv and saves processed artifacts.")
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint."""
    args = parse_args()
    config = ProjectConfig(random_seed=args.seed)
    if getattr(args, "quick", False):
        quick_preprocess_and_save()
        return
    run_pipeline(config)


def quick_preprocess_and_save() -> None:
    """Run the simplified preprocessing flow requested by the user.

    Steps:
    - Load and split data/raw/train.csv (80/10/10)
    - Build OHE features (token-level) and save encoder
    - Compute cosine similarity features and save vectorizer
    - Save processed splits and feature matrices
    """
    # ensure output dirs
    processed_dir = Path("data/processed")
    processed_dir.mkdir(parents=True, exist_ok=True)
    model_dir = Path("models") / "model_a" / "traditional"
    model_dir.mkdir(parents=True, exist_ok=True)

    train_df, val_df, test_df = load_and_split_race_data()

    # Build OHE features on train, apply to val/test
    X_train_ohe, y_train, encoder = build_ohe_features(train_df, encoder=None, fit=True)
    joblib.dump(encoder, model_dir / "ohe_encoder.pkl")

    X_val_ohe, y_val, _ = build_ohe_features(val_df, encoder=encoder, fit=False)
    X_test_ohe, y_test, _ = build_ohe_features(test_df, encoder=encoder, fit=False)

    # Cosine features
    sims_train, vectorizer = compute_cosine_features(train_df, vectorizer=None, fit=True)
    sims_val, _ = compute_cosine_features(val_df, vectorizer=vectorizer, fit=False)
    sims_test, _ = compute_cosine_features(test_df, vectorizer=vectorizer, fit=False)
    joblib.dump(vectorizer, model_dir / "count_vectorizer.pkl")

    # Combine features: hstack OHE + cosine (as a single column)
    X_train = sparse.hstack([X_train_ohe, sparse.csr_matrix(sims_train.reshape(-1, 1))], format="csr")
    X_val = sparse.hstack([X_val_ohe, sparse.csr_matrix(sims_val.reshape(-1, 1))], format="csr")
    X_test = sparse.hstack([X_test_ohe, sparse.csr_matrix(sims_test.reshape(-1, 1))], format="csr")

    # Save splits
    train_df.to_pickle(processed_dir / "train_df.pkl")
    val_df.to_pickle(processed_dir / "val_df.pkl")
    test_df.to_pickle(processed_dir / "test_df.pkl")

    # Save feature matrices (sparse) and labels
    sparse.save_npz(processed_dir / "X_train.npz", X_train)
    sparse.save_npz(processed_dir / "X_val.npz", X_val)
    sparse.save_npz(processed_dir / "X_test.npz", X_test)

    np.save(processed_dir / "y_train.npy", y_train)
    np.save(processed_dir / "y_val.npy", y_val)
    np.save(processed_dir / "y_test.npy", y_test)

    # Summary
    print("Saved processed splits to:", processed_dir)
    print("Split sizes (train/val/test):", len(train_df), len(val_df), len(test_df))
    try:
        vocab_size = len(encoder.classes_)
    except Exception:
        vocab_size = 0
    print("Vocabulary size:", vocab_size)
    print("Feature matrix shape (train):", X_train.shape)


if __name__ == "__main__":
    main()
