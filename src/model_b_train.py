"""Utilities for Model B training."""

from __future__ import annotations

import re
from collections import Counter
from functools import lru_cache
from typing import Dict, List

import numpy as np
from nltk.corpus import stopwords
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity

# ADD these two lines near the top, with the other sklearn imports
from sklearn.metrics import r2_score
import seaborn as sns


def extract_candidates(article_text: str, correct_answer: str, top_n: int = 50) -> List[str]:
	"""Extract top-N frequent non-stopword candidates from article text.

	Steps:
	1. Split article into words and remove NLTK English stopwords.
	2. Count word frequencies and keep top-N words.
	3. Remove the correct answer from candidates.
	4. Return candidate list.
	"""
	if not article_text:
		return []

	# Tokenize into words only and lowercase for consistent counting.
	tokens = re.findall(r"\b[a-zA-Z][a-zA-Z']*\b", str(article_text).lower())

	try:
		stop_words = set(stopwords.words("english"))
	except LookupError:
		# Fallback for environments where NLTK stopwords corpus is not downloaded.
		stop_words = {
			"a", "an", "the", "and", "or", "but", "if", "in", "on", "at", "to", "for", "of", "by",
			"with", "is", "are", "was", "were", "be", "been", "being", "this", "that", "these", "those",
			"it", "its", "as", "from", "about", "into", "than", "then", "so", "such", "not", "no", "can",
			"could", "should", "would", "will", "just", "very", "too", "also", "he", "she", "they", "we",
			"you", "i", "me", "my", "our", "their", "his", "her", "them", "us",
		}

	filtered = [tok for tok in tokens if tok not in stop_words]

	frequencies = Counter(filtered)
	candidates = [word for word, _ in frequencies.most_common(top_n)]

	# Remove the correct answer (exact and token-level for phrase answers).
	answer = str(correct_answer or "").strip().lower()
	answer_tokens = set(re.findall(r"\b[a-zA-Z][a-zA-Z']*\b", answer))
	candidates = [c for c in candidates if c != answer and c not in answer_tokens]

	return candidates


def _encode_text_with_ohe(text: str, ohe_encoder):
	"""Encode text into a vector using different possible encoder APIs."""
	# MultiLabelBinarizer-like (expects list of token lists).
	try:
		return ohe_encoder.transform([text.split()])
	except Exception:
		pass

	# OneHotEncoder-like (expects 2D feature array).
	try:
		return ohe_encoder.transform([[text]])
	except Exception:
		pass

	# Vectorizer-like (CountVectorizer/TfidfVectorizer expects list of strings).
	try:
		return ohe_encoder.transform([text])
	except Exception as exc:
		raise ValueError("Unsupported encoder type passed as ohe_encoder") from exc


def _char_match_score(a: str, b: str) -> float:
	"""Character-level overlap: common chars / total chars."""
	a = str(a or "").lower()
	b = str(b or "").lower()
	if not a and not b:
		return 0.0
	ca = Counter(a)
	cb = Counter(b)
	common = sum((ca & cb).values())
	total = max(len(a) + len(b), 1)
	return common / total


def rank_distractors(candidates, correct_answer, ohe_encoder):
	"""Rank distractor candidates and return top 3 strings.

	Features per candidate:
	- OHE cosine similarity to correct answer
	- Character-level match score
	- Passage frequency score

	A lightweight supervised scorer is trained on pseudo-labels using
	LogisticRegression (fallback: RandomForestClassifier).
	"""
	if not candidates:
		return []

	# Normalize and keep order-unique candidates.
	seen = set()
	normalized = []
	for c in candidates:
		if c is None:
			continue
		c_norm = str(c).strip()
		if not c_norm:
			continue
		key = c_norm.lower()
		if key in seen:
			continue
		seen.add(key)
		normalized.append(c_norm)

	if not normalized:
		return []

	answer = str(correct_answer or "").strip()
	freq_counter = Counter([str(c).strip().lower() for c in candidates if str(c).strip()])
	max_freq = max(freq_counter.values()) if freq_counter else 1

	answer_vec = _encode_text_with_ohe(answer, ohe_encoder)
	rows = []
	for cand in normalized:
		cand_vec = _encode_text_with_ohe(cand, ohe_encoder)
		try:
			cos = float(cosine_similarity(cand_vec, answer_vec)[0, 0])
		except Exception:
			cos = 0.0
		char_score = _char_match_score(cand, answer)
		freq_score = float(freq_counter.get(cand.lower(), 1)) / float(max_freq)
		rows.append((cand, cos, char_score, freq_score))

	if not rows:
		return []

	# Build numeric feature matrix.
	X = np.array([[r[1], r[2], r[3]] for r in rows], dtype=float)

	# Pseudo-labeling: candidates with lower cosine and moderate char overlap are positives.
	cos_vals = X[:, 0]
	char_vals = X[:, 1]
	freq_vals = X[:, 2]
	desirability = (1.0 - cos_vals) + (0.35 * freq_vals) - (0.25 * char_vals)
	threshold = float(np.median(desirability))
	y = (desirability >= threshold).astype(int)

	# Ensure at least two classes for training.
	if len(np.unique(y)) < 2:
		order = np.argsort(desirability)
		y = np.zeros(len(desirability), dtype=int)
		y[order[len(order) // 2 :]] = 1

	# Train a scoring model.
	try:
		clf = LogisticRegression(max_iter=500, random_state=42)
		clf.fit(X, y)
		scores = clf.predict_proba(X)[:, 1]
	except Exception:
		clf = RandomForestClassifier(n_estimators=200, random_state=42)
		clf.fit(X, y)
		scores = clf.predict_proba(X)[:, 1]

	# Soft preference for low cosine similarity while keeping learned score.
	final_scores = scores - (0.20 * cos_vals)
	order = np.argsort(-final_scores)

	# Diversity penalty: skip candidates too similar to already selected ones.
	selected = []
	selected_vecs = []
	for idx in order:
		cand = rows[idx][0]
		cand_lower = cand.lower()
		if cand_lower == answer.lower():
			continue

		cand_vec = _encode_text_with_ohe(cand, ohe_encoder)
		too_similar = False
		for j, prev in enumerate(selected):
			if _char_match_score(cand, prev) >= 0.70:
				too_similar = True
				break
			try:
				vec_sim = float(cosine_similarity(cand_vec, selected_vecs[j])[0, 0])
			except Exception:
				vec_sim = 0.0
			if vec_sim >= 0.90:
				too_similar = True
				break

		if too_similar:
			continue

		selected.append(cand)
		selected_vecs.append(cand_vec)
		if len(selected) == 3:
			break

	return selected


@lru_cache(maxsize=1)
def _load_word2vec_model():
	"""Load and cache the pre-trained Google News Word2Vec model."""
	try:
		import gensim.downloader as api
	except Exception as exc:
		raise ImportError("gensim is required for word2vec_distractors") from exc
	return api.load("word2vec-google-news-300")


def word2vec_distractors(correct_answer, article_text):
	"""Return top-3 distractors using pre-trained Word2Vec similarity.

	Process:
	- Load `word2vec-google-news-300` via `gensim.downloader.api.load`.
	- Query top-10 nearest words to `correct_answer`.
	- Filter out words that appear in `article_text`.
	- Return top-3 remaining words.
	"""
	answer = str(correct_answer or "").strip()
	if not answer:
		return []

	article_tokens = set(re.findall(r"\b[a-zA-Z][a-zA-Z']*\b", str(article_text or "").lower()))

	model = _load_word2vec_model()

	# Try answer as-is, then with underscores for multi-word phrases.
	queries = [answer]
	if " " in answer:
		queries.append(answer.replace(" ", "_"))

	similar = []
	for q in queries:
		try:
			similar = model.most_similar(q, topn=10)
			if similar:
				break
		except Exception:
			continue

	if not similar:
		return []

	results = []
	seen = set()
	answer_l = answer.lower()
	for word, _score in similar:
		w = str(word).strip()
		w_norm = w.replace("_", " ").lower()
		if not w_norm or w_norm == answer_l:
			continue
		if w_norm in seen:
			continue
		# Filter out words already present in article text.
		w_tokens = set(re.findall(r"\b[a-zA-Z][a-zA-Z']*\b", w_norm))
		if w_tokens and w_tokens.issubset(article_tokens):
			continue
		seen.add(w_norm)
		results.append(w.replace("_", " "))
		if len(results) == 3:
			break

	return results


def compare_distractor_methods(candidates, correct_answer, article_text, ohe_encoder, gold_distractors):
	"""Compare OHE-rank vs Word2Vec distractors using Precision/Recall.

	Returns a dict with predictions and metrics for both methods.
	"""
	gold = set([str(x).strip().lower() for x in gold_distractors if str(x).strip()])

	def _precision_recall(preds: List[str]) -> Dict[str, float]:
		pred_set = set([str(x).strip().lower() for x in preds if str(x).strip()])
		if not pred_set:
			return {"precision": 0.0, "recall": 0.0}
		tp = len(pred_set & gold)
		precision = tp / len(pred_set) if pred_set else 0.0
		recall = tp / len(gold) if gold else 0.0
		return {"precision": precision, "recall": recall}

	ohe_preds = rank_distractors(candidates, correct_answer, ohe_encoder)
	w2v_preds = word2vec_distractors(correct_answer, article_text)

	ohe_metrics = _precision_recall(ohe_preds)
	w2v_metrics = _precision_recall(w2v_preds)

	print("Method            Precision    Recall")
	print(f"OHE-rank          {ohe_metrics['precision']:.4f}      {ohe_metrics['recall']:.4f}")
	print(f"Word2Vec          {w2v_metrics['precision']:.4f}      {w2v_metrics['recall']:.4f}")

	return {
		"ohe": {"predictions": ohe_preds, **ohe_metrics},
		"word2vec": {"predictions": w2v_preds, **w2v_metrics},
	}


@lru_cache(maxsize=1)
def _load_spacy_model():
	"""Load and cache a spaCy English pipeline for sentence splitting."""
	try:
		import spacy
		return spacy.load("en_core_web_md")
	except Exception:
		try:
			import spacy
			return spacy.load("en_core_web_sm")
		except Exception:
			import spacy
			nlp = spacy.blank("en")
			if "sentencizer" not in nlp.pipe_names:
				nlp.add_pipe("sentencizer")
			return nlp


def _token_set(text: str) -> set:
	"""Tokenize text to lowercase alpha tokens."""
	return set(re.findall(r"\b[a-zA-Z][a-zA-Z']*\b", str(text or "").lower()))


def generate_hints(article_text, question_text, correct_answer):
	"""Generate top-3 hint sentences using 3 engineered features + LogisticRegression.

	Features per sentence:
	- keyword_overlap: shared token count between sentence and question
	- position_score: higher near start/end of article
	- sentence_length: normalized length score

	Returns [hint1, hint2, hint3] where hint1 is most general and hint3 most explicit.
	"""
	article = str(article_text or "").strip()
	question = str(question_text or "").strip()
	answer = str(correct_answer or "").strip().lower()
	if not article:
		return []

	nlp = _load_spacy_model()
	doc = nlp(article)
	sentences = [s.text.strip() for s in doc.sents if s.text and s.text.strip()]
	if not sentences:
		return []

	q_tokens = _token_set(question)
	a_tokens = _token_set(answer)
	n_sent = len(sentences)

	rows = []
	for i, sent in enumerate(sentences):
		s_tokens = _token_set(sent)
		keyword_overlap = float(len(s_tokens & q_tokens))

		# High near start/end, lower in the middle.
		if n_sent <= 1:
			position_score = 1.0
		else:
			pos = i / float(n_sent - 1)
			position_score = abs((2.0 * pos) - 1.0)

		# Normalized sentence length score in [0,1], saturating around 25 words.
		word_count = max(len(re.findall(r"\b\w+\b", sent)), 1)
		sentence_length = min(word_count / 25.0, 1.0)

		answer_overlap = float(len(s_tokens & a_tokens))
		rows.append((sent, keyword_overlap, position_score, sentence_length, answer_overlap))

	X = np.array([[r[1], r[2], r[3]] for r in rows], dtype=float)

	# Pseudo-label for training: explicit sentences likely mention answer and share question keywords.
	raw_target = (0.65 * np.array([r[4] for r in rows])) + (0.35 * np.array([r[1] for r in rows]))
	threshold = float(np.median(raw_target))
	y = (raw_target >= threshold).astype(int)
	if len(np.unique(y)) < 2:
		order = np.argsort(raw_target)
		y = np.zeros(len(raw_target), dtype=int)
		y[order[len(order) // 2 :]] = 1

	clf = LogisticRegression(max_iter=500, random_state=42)
	clf.fit(X, y)
	scores = clf.predict_proba(X)[:, 1]

	# Pick top-3 by score, then order low->mid->high for Hint1/2/3 semantics.
	top_idx = np.argsort(-scores)[:3]
	selected = sorted([(sentences[i], float(scores[i])) for i in top_idx], key=lambda t: t[1])

	# Return only sentence strings: Hint1 (lowest) ... Hint3 (highest).
	return [s for s, _ in selected]

def evaluate_model_b(test_df):
    """Evaluate Model B distractor generation and hint generation pipelines.

    Distractor metrics (per row):
      - Precision: fraction of generated distractors that are NOT the correct answer
      - Recall: fraction of original RACE wrong options recovered by the pipeline
      - F1: harmonic mean of Precision and Recall

    Hint metrics (per row):
      - Precision@K: fraction of top-K hints overlapping with the gold answer sentence
      - R² Score: correlation between predicted hint relevance scores and true labels

    Plots a confusion matrix (TP/FP/FN/TN) for distractor correctness predictions.
    Prints all metrics in formatted tables.

    Parameters
    ----------
    test_df : pd.DataFrame
        Must contain columns: 'article', 'question', 'answer' (correct answer string),
        'A', 'B', 'C', 'D' (the four RACE options).
        Optionally 'answer_key' (one of A/B/C/D) to identify the correct option letter.
    """
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics import r2_score
    from sklearn.preprocessing import MultiLabelBinarizer
    from sklearn.metrics import confusion_matrix as sk_confusion_matrix

    # ------------------------------------------------------------------ #
    # 0. Build OHE encoder from test_df (fit on available text)           #
    # ------------------------------------------------------------------ #
    mlb = MultiLabelBinarizer(sparse_output=False)
    all_texts = []
    for _, row in test_df.iterrows():
        combined = " ".join([
            str(row.get("article", "")),
            str(row.get("question", "")),
            str(row.get("A", "")),
            str(row.get("B", "")),
            str(row.get("C", "")),
            str(row.get("D", "")),
        ])
        all_texts.append(combined.lower().split())
    mlb.fit(all_texts)

    # ------------------------------------------------------------------ #
    # 1. Distractor evaluation                                            #
    # ------------------------------------------------------------------ #
    distractor_rows = []
    # For confusion matrix: each generated distractor is a prediction
    # True label = 1 if it's a genuine wrong option, 0 if it's the correct answer
    cm_y_true = []
    cm_y_pred = []  # 1 = predicted as distractor (always 1 by design), 0 = filtered out

    for _, row in test_df.iterrows():
        article   = str(row.get("article", ""))
        question  = str(row.get("question", ""))
        answer    = str(row.get("answer", "")).strip()

        # Determine which letter is correct and collect the 3 wrong options as gold
        answer_key = str(row.get("answer_key", "")).strip().upper()
        all_options = {
            "A": str(row.get("A", "")).strip(),
            "B": str(row.get("B", "")).strip(),
            "C": str(row.get("C", "")).strip(),
            "D": str(row.get("D", "")).strip(),
        }
        if answer_key in all_options:
            gold_distractors = [v for k, v in all_options.items() if k != answer_key and v]
            if not answer:
                answer = all_options[answer_key]
        else:
            # Fallback: treat options that don't match 'answer' as gold distractors
            gold_distractors = [v for v in all_options.values() if v.lower() != answer.lower() and v]

        gold_set = set(g.lower() for g in gold_distractors if g)

        # Extract candidates and rank distractors
        candidates = extract_candidates(article, answer, top_n=50)
        try:
            generated = rank_distractors(candidates, answer, mlb)
        except Exception:
            generated = candidates[:3]

        gen_lower = [g.lower() for g in generated]

        # --- Precision: fraction of generated that are NOT the correct answer ---
        correct_lower = answer.lower()
        not_correct = [g for g in gen_lower if g != correct_lower]
        precision = len(not_correct) / len(gen_lower) if gen_lower else 0.0

        # --- Recall: fraction of gold wrong options recovered ---
        recovered = [g for g in gen_lower if g in gold_set]
        recall = len(recovered) / len(gold_set) if gold_set else 0.0

        # --- F1 ---
        if precision + recall > 0:
            f1 = 2 * precision * recall / (precision + recall)
        else:
            f1 = 0.0

        distractor_rows.append({
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "n_generated": len(generated),
            "n_gold": len(gold_distractors),
        })

        # Confusion matrix data:
        # Each generated distractor is "predicted positive" (distractor).
        # True label: 1 if it's in gold wrong options, 0 if it's the correct answer.
        for g in gen_lower:
            cm_y_pred.append(1)
            if g in gold_set:
                cm_y_true.append(1)   # TP: recovered a real wrong option
            elif g == correct_lower:
                cm_y_true.append(0)   # FP: generated the correct answer as a distractor
            else:
                cm_y_true.append(0)   # FP: novel distractor not in gold (penalised here)
        # For each gold distractor NOT generated → FN
        for g in gold_set:
            if g not in gen_lower:
                cm_y_true.append(1)
                cm_y_pred.append(0)   # FN

    dist_df = pd.DataFrame(distractor_rows)
    avg_dist = dist_df[["precision", "recall", "f1"]].mean()

    # ------------------------------------------------------------------ #
    # 2. Hint evaluation                                                  #
    # ------------------------------------------------------------------ #
    hint_rows = []
    all_true_relevance = []
    all_pred_scores    = []

    for _, row in test_df.iterrows():
        article  = str(row.get("article", ""))
        question = str(row.get("question", ""))
        answer   = str(row.get("answer", "")).strip()

        if not article.strip():
            continue

        hints = generate_hints(article, question, answer)

        # Gold answer sentence: sentence in article with highest answer token overlap
        nlp = _load_spacy_model()
        doc = nlp(article)
        sentences = [s.text.strip() for s in doc.sents if s.text.strip()]
        if not sentences:
            continue

        a_tokens = _token_set(answer)
        overlaps = [len(_token_set(s) & a_tokens) for s in sentences]
        gold_idx = int(np.argmax(overlaps)) if overlaps else 0
        gold_sentence = sentences[gold_idx].lower()

        # Precision@K: fraction of top-K hints overlapping with gold answer sentence
        K = len(hints)
        if K == 0:
            hint_rows.append({"precision_at_k": 0.0, "K": 0})
            continue

        hits = sum(
            1 for h in hints
            if len(_token_set(h) & _token_set(gold_sentence)) > 0
        )
        precision_at_k = hits / K
        hint_rows.append({"precision_at_k": precision_at_k, "K": K})

        # R² data: build pseudo relevance scores for sentences
        # true relevance = normalised overlap with gold sentence tokens
        gold_tokens = _token_set(gold_sentence)
        n_sent = len(sentences)
        for i, sent in enumerate(sentences):
            true_rel = len(_token_set(sent) & a_tokens) / max(len(a_tokens), 1)
            all_true_relevance.append(true_rel)

        # predicted relevance: position in hint list (higher = more relevant)
        hint_set_lower = [h.lower() for h in hints]
        for i, sent in enumerate(sentences):
            sent_lower = sent.lower()
            if sent_lower in hint_set_lower:
                rank = hint_set_lower.index(sent_lower)
                pred_rel = 1.0 - (rank / max(len(hints), 1))
            else:
                pred_rel = 0.0
            all_pred_scores.append(pred_rel)

    hint_df = pd.DataFrame(hint_rows)
    avg_hint_prec = hint_df["precision_at_k"].mean() if not hint_df.empty else float("nan")

    r2 = float("nan")
    if all_true_relevance and all_pred_scores and len(all_true_relevance) == len(all_pred_scores):
        try:
            r2 = r2_score(all_true_relevance, all_pred_scores)
        except Exception:
            r2 = float("nan")

    # ------------------------------------------------------------------ #
    # 3. Print formatted metrics tables                                   #
    # ------------------------------------------------------------------ #
    header_dist = f"{'Metric':<20} {'Value':>10}"
    sep = "-" * 32
    print("\n" + "=" * 32)
    print("  DISTRACTOR EVALUATION")
    print("=" * 32)
    print(header_dist)
    print(sep)
    print(f"{'Precision (avg)':<20} {avg_dist['precision']:>10.4f}")
    print(f"{'Recall (avg)':<20} {avg_dist['recall']:>10.4f}")
    print(f"{'F1 (avg)':<20} {avg_dist['f1']:>10.4f}")
    print(f"{'Rows evaluated':<20} {len(dist_df):>10}")

    print("\n" + "=" * 32)
    print("  HINT EVALUATION")
    print("=" * 32)
    print(header_dist)
    print(sep)
    print(f"{'Precision@K (avg)':<20} {avg_hint_prec:>10.4f}")
    print(f"{'R² Score':<20} {r2:>10.4f}")
    print(f"{'Rows evaluated':<20} {len(hint_df):>10}")

    # ------------------------------------------------------------------ #
    # 4. Confusion Matrix plot                                            #
    # ------------------------------------------------------------------ #
    if cm_y_true and cm_y_pred:
        cm = sk_confusion_matrix(cm_y_true, cm_y_pred, labels=[0, 1])
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Not Distractor", "Distractor"],
            yticklabels=["Not Distractor", "Distractor"],
            ax=ax,
        )
        ax.set_xlabel("Predicted", fontsize=12)
        ax.set_ylabel("True", fontsize=12)
        ax.set_title("Distractor Prediction Confusion Matrix", fontsize=13)
        plt.tight_layout()
        plt.savefig("distractor_confusion_matrix.png", dpi=150)
        plt.show()
        print("\nConfusion matrix saved to: distractor_confusion_matrix.png")

    return {
        "distractor": {
            "precision": float(avg_dist["precision"]),
            "recall":    float(avg_dist["recall"]),
            "f1":        float(avg_dist["f1"]),
        },
        "hint": {
            "precision_at_k": float(avg_hint_prec),
            "r2_score":       float(r2),
        },
    }
