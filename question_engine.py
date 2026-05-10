"""
question_engine.py
==================
Drop-in replacement for the cloze-deletion MCQ generation.
Produces RACE-style reading comprehension questions:
  - Who/What/Where/When/Why/How questions from passage content
  - Proper answer extracted from the passage (not a missing word)
  - Three plausible distractors ranked by cosine similarity

No neural networks. No external APIs. Pure sklearn + spaCy.

Usage:
    from question_engine import generate_race_style_mcqs
    questions = generate_race_style_mcqs(passage_text, num_questions=5)
    # returns list of dicts: {question, options, answer, answer_idx}
"""

import re
import random
import string
import numpy as np
import spacy
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from collections import Counter

# ── load spaCy model once at import time ──────────────────────────────────────
try:
    nlp = spacy.load("en_core_web_md")
except OSError:
    # fallback to small model if md not installed
    nlp = spacy.load("en_core_web_sm")

# ─────────────────────────────────────────────────────────────────────────────
# PART 1 — ANSWER CANDIDATE EXTRACTION
# Extract meaningful answer spans from the passage using spaCy NER + noun chunks
# ─────────────────────────────────────────────────────────────────────────────

def extract_answer_candidates(doc):
    """
    Extract candidate answer spans from a spaCy Doc.
    Priority order:
      1. Named entities (PERSON, ORG, GPE, DATE, EVENT, LAW, PRODUCT, WORK_OF_ART)
      2. Noun chunks that are informative (length > 1 word, not pronouns)
      3. Verb phrases indicating key actions
    Returns list of (span_text, span_type, sentence) tuples.
    """
    candidates = []
    seen = set()

    # Priority 1 — Named Entities
    priority_ent_types = {
        "PERSON", "ORG", "GPE", "LOC", "DATE", "TIME",
        "EVENT", "LAW", "PRODUCT", "WORK_OF_ART", "NORP", "FAC"
    }
    for ent in doc.ents:
        if ent.label_ in priority_ent_types:
            text = ent.text.strip()
            sent = ent.sent.text.strip()
            if text not in seen and len(text) > 2:
                candidates.append((text, ent.label_, sent))
                seen.add(text)

    # Priority 2 — Noun chunks (skip single pronouns and very short ones)
    skip_words = {"he", "she", "it", "they", "we", "i", "you", "this", "that",
                  "these", "those", "which", "who", "what"}
    for chunk in doc.noun_chunks:
        text = chunk.text.strip()
        if (text.lower() not in skip_words
                and text not in seen
                and len(text.split()) >= 1
                and len(text) > 3):
            # prefer multi-word chunks and chunks with adjectives
            label = "NOUN_CHUNK"
            if any(t.pos_ in ("PROPN", "NNP") for t in chunk):
                label = "PROPER_NOUN_CHUNK"
            candidates.append((text, label, chunk.sent.text.strip()))
            seen.add(text)

    return candidates


# ─────────────────────────────────────────────────────────────────────────────
# PART 2 — QUESTION TEMPLATE ENGINE
# Converts (sentence, answer_span) into a natural Wh-question
# ─────────────────────────────────────────────────────────────────────────────

# Maps entity type → question word
ENT_TO_WH = {
    "PERSON":       "Who",
    "ORG":          "What organization",
    "GPE":          "Where",
    "LOC":          "Where",
    "FAC":          "Where",
    "DATE":         "When",
    "TIME":         "When",
    "EVENT":        "What event",
    "LAW":          "What law",
    "PRODUCT":      "What",
    "WORK_OF_ART":  "What",
    "NORP":         "Which group",
    "NOUN_CHUNK":   "What",
    "PROPER_NOUN_CHUNK": "What",
}

# Patterns to clean up question wording
_CLEANUP = [
    (r"\s{2,}", " "),
    (r"\s([,\.\!\?])", r"\1"),
    (r"\s'", "'"),
    (r"^\s+", ""),
]


def _clean(text):
    for pat, rep in _CLEANUP:
        text = re.sub(pat, rep, text)
    return text.strip()


def _replace_answer_in_sentence(sentence, answer):
    """
    Replace the answer span in the sentence with a blank placeholder,
    then rephrase as a question.
    Returns (question_string, wh_word) or None if replacement fails.
    """
    # Case-insensitive replacement — find exact position
    idx = sentence.lower().find(answer.lower())
    if idx == -1:
        return None

    before = sentence[:idx].strip()
    after  = sentence[idx + len(answer):].strip()

    # Remove trailing punctuation from sentence to make question
    after_clean = after.rstrip(".!;:")

    return before, after_clean


def make_question(sentence, answer, span_type):
    """
    Build a natural reading-comprehension question from a sentence and answer.
    Strategy:
      - Use the entity type to pick the right Wh-word
      - Restructure: 'According to the passage, [inverted clause]?'
    Returns question string or None.
    """
    wh = ENT_TO_WH.get(span_type, "What")
    result = _replace_answer_in_sentence(sentence, answer)
    if result is None:
        return None

    before, after = result

    # Build question variants
    variants = []

    # Pattern A: "What did [subject] do?"  — restructured
    doc_sent = nlp(sentence)
    subj = None
    root_verb = None
    for token in doc_sent:
        if token.dep_ in ("nsubj", "nsubjpass") and subj is None:
            subj = token.text
        if token.dep_ == "ROOT":
            root_verb = token

    # Pattern B: Direct replacement question
    # "The Taliban captured [answer]" → "What did the Taliban capture?"
    if before and root_verb:
        # Try to form: Wh + aux + subject + verb-stem + after?
        verb_text = root_verb.text
        verb_lemma = root_verb.lemma_

        # Determine tense for auxiliary
        if root_verb.tag_ in ("VBD", "VBN"):   # past
            aux = "did"
            verb_use = verb_lemma
        elif root_verb.tag_ in ("VBZ", "VBP"):  # present
            aux = "does" if subj and not subj.lower() in ("they","we","i","you") else "do"
            verb_use = verb_lemma
        elif root_verb.tag_ == "VBG":           # gerund/progressive
            aux = "was"
            verb_use = verb_text
        else:
            aux = "did"
            verb_use = verb_lemma

        if subj:
            q = f"{wh} {aux} {subj} {verb_use}"
            if after:
                q += f" {after}"
            q = _clean(q) + "?"
            variants.append(q)

    # Pattern C: Simpler — "According to the passage, what [before] ___?"
    if before:
        q = f"According to the passage, {wh.lower()} {before.lower()}"
        if after:
            q += f" {after}"
        q = _clean(q.capitalize()) + "?"
        variants.append(q)

    # Pattern D: Bare question
    if before and after:
        q = f"{wh} {before.lower()} _____ {after}?"
        variants.append(_clean(q))

    if not variants:
        return None

    # Pick the shortest clean variant (usually most readable)
    variants = [v for v in variants if 15 < len(v) < 200]
    if not variants:
        return None
    return min(variants, key=len)


# ─────────────────────────────────────────────────────────────────────────────
# PART 3 — DISTRACTOR GENERATION
# Three strategies ranked and combined:
#   A) OHE + cosine similarity (similar but not correct)
#   B) Same entity-type candidates from passage
#   C) Frequency-based substitution
# ─────────────────────────────────────────────────────────────────────────────

def _ohe_cosine_distractors(answer, candidates, top_n=10):
    """
    Rank candidate strings by cosine similarity to the answer
    using One-Hot Encoding (CountVectorizer char n-grams).
    Returns candidates sorted by DESCENDING similarity (most similar first).
    """
    if not candidates:
        return []

    texts = [answer] + candidates
    try:
        vec = CountVectorizer(analyzer="char_wb", ngram_range=(2, 3), min_df=1)
        X = vec.fit_transform(texts)
        sims = cosine_similarity(X[0:1], X[1:])[0]  # similarity of answer vs each candidate
        ranked = sorted(zip(candidates, sims), key=lambda x: x[1], reverse=True)
        # We want distractors that are SIMILAR in form (plausible) but will be checked
        # to be NOT equal to the correct answer
        return [c for c, _ in ranked[:top_n]]
    except Exception:
        return candidates[:top_n]


def _spacy_vector_distractors(answer, doc, n=6):
    """
    Use spaCy word vectors to find semantically similar words in the passage.
    """
    ans_tok = nlp(answer)
    if not ans_tok.has_vector:
        return []

    scored = []
    seen = set()
    for token in doc:
        if (token.is_alpha
                and not token.is_stop
                and token.has_vector
                and token.text.lower() != answer.lower()
                and token.text not in seen
                and len(token.text) > 2):
            sim = ans_tok.similarity(nlp(token.text))
            scored.append((token.text, sim))
            seen.add(token.text)

    scored.sort(key=lambda x: x[1], reverse=True)
    return [t for t, _ in scored[:n]]


def _frequency_distractors(answer, doc, n=6):
    """
    Find high-frequency content words in the passage that are NOT the answer.
    Same POS as the answer preferred.
    """
    ans_doc = nlp(answer)
    ans_pos = ans_doc[0].pos_ if len(ans_doc) > 0 else "NOUN"

    freq = Counter()
    for token in doc:
        if (token.is_alpha
                and not token.is_stop
                and token.pos_ in ("NOUN", "PROPN", "ADJ", "VERB")
                and token.text.lower() != answer.lower()
                and len(token.text) > 2):
            freq[token.text] += 1

    # prefer same POS
    same_pos = [w for w in freq if nlp(w)[0].pos_ == ans_pos]
    ranked = sorted(same_pos, key=lambda w: freq[w], reverse=True)
    if len(ranked) < n:
        ranked += [w for w in sorted(freq, key=freq.get, reverse=True) if w not in ranked]
    return ranked[:n]


def generate_distractors(answer, doc, num_distractors=3):
    """
    Combine all three distractor strategies, deduplicate, and pick best 3.
    """
    passage_candidates = [
        tok.text for tok in doc
        if tok.is_alpha and not tok.is_stop and tok.text.lower() != answer.lower()
        and len(tok.text) > 2
    ]

    # Strategy A — OHE cosine similarity (surface similarity)
    ohe_cands = _ohe_cosine_distractors(answer, list(set(passage_candidates)))

    # Strategy B — spaCy semantic similarity
    vec_cands = _spacy_vector_distractors(answer, doc)

    # Strategy C — frequency-based
    freq_cands = _frequency_distractors(answer, doc)

    # Merge: A has highest priority (most surface-plausible)
    merged = []
    seen_lower = {answer.lower()}
    for pool in [ohe_cands, vec_cands, freq_cands]:
        for cand in pool:
            cl = cand.lower()
            if cl not in seen_lower and cand.strip():
                merged.append(cand)
                seen_lower.add(cl)
            if len(merged) >= num_distractors * 3:
                break

    # Diversity penalty — avoid distractors too similar to each other
    final = []
    for cand in merged:
        if len(final) >= num_distractors:
            break
        too_similar = False
        for chosen in final:
            # simple character overlap check
            set_a = set(cand.lower().split())
            set_b = set(chosen.lower().split())
            overlap = len(set_a & set_b) / max(len(set_a | set_b), 1)
            if overlap > 0.7:
                too_similar = True
                break
        if not too_similar:
            final.append(cand)

    # Pad if still not enough
    while len(final) < num_distractors:
        fallback = [t.text for t in doc if t.is_alpha and t.text.lower() not in seen_lower and len(t.text) > 2]
        if fallback:
            pick = random.choice(fallback)
            final.append(pick)
            seen_lower.add(pick.lower())
        else:
            final.append("N/A")

    return final[:num_distractors]


# ─────────────────────────────────────────────────────────────────────────────
# PART 4 — QUESTION RANKER (sklearn-based)
# Scores each (question, answer) pair for quality before returning to user
# ─────────────────────────────────────────────────────────────────────────────

def _score_question(question, answer, sentence, passage_length):
    """
    Heuristic ML-style scoring for question quality (no training needed).
    Returns float score — higher = better question.
    Criteria:
      - Question starts with a proper Wh-word
      - Answer is a Named Entity (preferred)
      - Question is not too short or too long
      - Question contains passage-relevant words
    """
    score = 0.0

    q_lower = question.lower()

    # Reward proper Wh-question starters
    wh_words = ["who", "what", "where", "when", "why", "how", "which"]
    if any(q_lower.startswith(w) for w in wh_words):
        score += 3.0

    # Reward "according to the passage" framing
    if "according to" in q_lower:
        score += 1.0

    # Penalize questions that are just cloze (have "___" style blanks)
    if "____" in question:
        score -= 2.0

    # Reward longer, more informative answers
    score += min(len(answer.split()), 4) * 0.5

    # Reward longer questions (more context = more readable)
    words = len(question.split())
    if 8 <= words <= 25:
        score += 2.0
    elif words < 6:
        score -= 2.0

    # Penalize questions ending without "?"
    if not question.strip().endswith("?"):
        score -= 1.0

    # Reward questions whose answer is a named entity (more informative)
    doc_ans = nlp(answer)
    if doc_ans.ents:
        score += 2.0

    return score


# ─────────────────────────────────────────────────────────────────────────────
# PART 5 — MAIN PUBLIC FUNCTION
# ─────────────────────────────────────────────────────────────────────────────

def generate_race_style_mcqs(passage_text, num_questions=5):
    """
    Generate RACE-style reading comprehension MCQs from a passage.

    Args:
        passage_text (str): The reading passage (any length).
        num_questions (int): How many MCQs to return.

    Returns:
        list of dict, each with keys:
            question  (str)  — the question text
            options   (list) — [opt_A, opt_B, opt_C, opt_D]
            answer    (str)  — the correct answer text
            answer_idx (int) — index 0-3 of the correct option in options[]

    Example:
        >>> mcqs = generate_race_style_mcqs(passage, num_questions=5)
        >>> for m in mcqs:
        ...     print(m['question'])
        ...     for i, o in enumerate(m['options']):
        ...         marker = '✓' if i == m['answer_idx'] else ' '
        ...         print(f"  [{marker}] {chr(65+i)}. {o}")
    """
    if not passage_text or len(passage_text.strip()) < 50:
        return []

    doc = nlp(passage_text)
    candidates = extract_answer_candidates(doc)

    if not candidates:
        return []

    # Build scored (question, answer, distractors) triples
    scored_mcqs = []
    used_answers = set()

    # Shuffle candidates so we don't always pick from sentence 1
    random.shuffle(candidates)

    for answer_text, span_type, source_sent in candidates:
        # Skip duplicate answers
        if answer_text.lower() in used_answers:
            continue

        # Skip very long answers (hard to make good distractors)
        if len(answer_text.split()) > 6:
            continue

        question = make_question(source_sent, answer_text, span_type)
        if question is None:
            continue

        # Skip low-quality auto-generated questions
        score = _score_question(question, answer_text, source_sent, len(passage_text))
        if score < 1.0:
            continue

        distractors = generate_distractors(answer_text, doc, num_distractors=3)
        if len(distractors) < 3:
            continue

        scored_mcqs.append((score, question, answer_text, distractors))
        used_answers.add(answer_text.lower())

        # Collect more than needed so we can pick the best ones
        if len(scored_mcqs) >= num_questions * 4:
            break

    if not scored_mcqs:
        return []

    # Sort by score descending, take top num_questions
    scored_mcqs.sort(key=lambda x: x[0], reverse=True)
    top = scored_mcqs[:num_questions]

    # Assemble final output
    results = []
    for score, question, answer, distractors in top:
        # Shuffle answer position so it is not always option A
        options = distractors[:3] + [answer]
        random.shuffle(options)
        answer_idx = options.index(answer)

        results.append({
            "question":    question,
            "options":     options,
            "answer":      answer,
            "answer_idx":  answer_idx,
        })

    return results


# ─────────────────────────────────────────────────────────────────────────────
# PART 6 — LEGACY WRAPPER (drop-in for the original generate_mcqs signature)
# ─────────────────────────────────────────────────────────────────────────────

def generate_mcqs_legacy(text, num_questions=5):
    """
    Wrapper that matches the original app.py generate_mcqs() return format:
    Returns list of (question_str, options_list, answer_str)
    so existing Flask routes do not break.
    """
    mcqs = generate_race_style_mcqs(text, num_questions)
    legacy = []
    for m in mcqs:
        legacy.append((m["question"], m["options"], m["answer"]))
    return legacy


# ─────────────────────────────────────────────────────────────────────────────
# QUICK TEST — run this file directly to verify on sample text
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    sample = """
    The Taliban, which had continued to capture and contest territory across the country 
    despite ongoing peace talks with the Afghan government, ramped up attacks on ANDSF 
    bases and outposts and began to rapidly seize more cities. On August 6, 2021, the Taliban 
    captured the capital of southern Nimruz Province, the first provincial capital to fall. 
    Within days, the Taliban captured more than ten other capitals, including Mazar-i-Sharif 
    in the north and Jalalabad in the east, leaving Kabul the only major urban area under 
    government control. The Taliban entered Kabul on August 15, 2021. President Ashraf Ghani 
    fled the country, and the Taliban declared the Islamic Emirate of Afghanistan restored.
    The U.S.-led coalition formally ended its combat mission in 2014, after which the Afghan 
    National Defense and Security Forces faced significant challenges in holding territory.
    """

    print("=" * 60)
    print("RACE-STYLE MCQ GENERATION TEST")
    print("=" * 60)
    mcqs = generate_race_style_mcqs(sample, num_questions=5)
    for i, m in enumerate(mcqs, 1):
        print(f"\nQ{i}: {m['question']}")
        for j, opt in enumerate(m['options']):
            marker = "✓" if j == m['answer_idx'] else " "
            print(f"   [{marker}] {chr(65+j)}. {opt}")
    print("\nDone.")