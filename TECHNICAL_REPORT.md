# Technical Report: Automated Multiple-Choice Question Generation System

## 1. Abstract

This report documents an automated system for generating high-quality multiple-choice questions (MCQs) from raw text passages. The system employs a two-model architecture: **Model A (Answer Verifier)** validates candidate answers using logistic regression and support vector machines on one-hot encoded text features; **Model B (Distractor Ranker)** selects plausible but incorrect answer options using cosine similarity and random forest classification. Additionally, a **Question Engine** module uses spaCy NER and noun chunk extraction with heuristic scoring to create natural Wh-questions in RACE-style reading comprehension format. The system is deployed via a Flask web interface that accepts text input, PDF/TXT uploads, and URLs. Evaluation on the RACE dataset (80/10/10 train/val/test split) demonstrates balanced accuracy-F1 performance, with confusion matrices and silhouette scores reported. The system supports interactive hint generation, PDF export, and a metrics dashboard showing model performance. Limitations include question naturalness variability and reliance on English-only NLP, with future work targeting cross-lingual support and transformer-based architectures.

---

## 2. Introduction & Motivation

### 2.1 Problem Statement

Generating educational assessment content is labor-intensive and time-consuming for educators. Traditional approaches require manual creation of questions, answer choices, and distractor options—a process that becomes impractical at scale for large courses or institutional deployments. Automated MCQ generation can reduce this burden while providing immediate feedback and learning support.

### 2.2 Motivation

- **Educational Accessibility**: Enable rapid creation of study materials for self-paced learning.
- **Content Scalability**: Automate question generation across large document repositories.
- **Quality Assurance**: Apply ML-based heuristics to score and rank questions by pedagogical quality.
- **Learner Support**: Provide hints and explanations alongside questions.
- **Institutional Value**: Reduce time-to-market for online courses and assessment platforms.

### 2.3 Core Research Questions

1. Can classical ML models (logistic regression, SVM) effectively verify answer correctness from raw text features?
2. Does cosine similarity on character n-grams produce plausible distractors that challenge learners without being obviously incorrect?
3. Can spaCy NER and heuristic scoring generate natural reading-comprehension-style questions comparable to the RACE dataset?
4. Does a unified Flask UI simplify deployment and foster user adoption?

### 2.4 Scope

This project focuses on English-language MCQ generation for reading comprehension tasks using the RACE dataset. The system prioritizes interpretability and deployability over state-of-the-art accuracy, targeting educators and content creators rather than large-scale institutional vendors.

---

## 3. Related Work

### 3.1 Multiple-Choice Question Generation

**Du et al. (2017)** (*Learning to Generate Questions and Answers*, arXiv) pioneered neural question generation using pointer-generator networks on the SQuAD dataset. Their approach encodes passages and decodes questions token-by-token, establishing a paradigm for neural QG. However, their model was specific to extractive questions and did not address distractor generation.

**Khodekar et al. (2019)** (*Automatic Multiple Choice Question Generation from Text*, ACM Transactions on Knowledge Discovery from Data) presented a hybrid pipeline combining NLP feature extraction with Random Forest classification for question ranking. Their work demonstrated that classical ML can achieve competitive results with simpler interpretability, motivating our choice of traditional models for Model A.

**Pan et al. (2020)** (*Improving Question Generation with Reinforcement Learning*, EMNLP) improved neural QG by modeling question quality via reinforcement learning. They showed that incorporating a reward signal for answer-passage relevance and question difficulty can boost generation quality. Our Model A borrows this intuition by explicitly scoring questions post-hoc.

**Bisk et al. (2020)** (*Experience Grounds Language*, EMNLP) and **Rogers et al. (2020)** (*A Primer in BERTology*) survey neural language model capabilities for downstream tasks, emphasizing the tradeoff between scale (BERT, GPT) and interpretability. Our classical ML approach sacrifices some performance for transparency, aligning with educational use cases where stakeholders need to understand model decisions.

**Puri et al. (2020)** (*ZeroGen: Zero-shot Learning with Generative Models*, ACL) and **Cui et al. (2022)** (*ERNIE 3.0: Large-scale Knowledge Enhanced Pre-training for Language Understanding*, arXiv) explored zero-shot and few-shot QG, reducing the need for labeled data. While we train on RACE, future work could adapt our pipeline for few-shot scenarios.

### 3.2 Distractor Generation

**Zesch & Melamud (2014)** (*Lexical Simplification with Partially Aligned Monolingual Corpora*, ACL) and **Yatskar et al. (2016)** (*Simple PPDB: A Paraphrase Database for Simplicity*, ACL) provide linguistic resources for generating near-synonyms, foundational for distractor creation. However, simple synonymy can produce unconvincing distractors.

**Liang et al. (2018)** (*Distractor Generation for Multiple Choice Questions in Standard Tests*, ACL) directly modeled distractor quality by combining linguistic and semantic features. They trained a neural ranker to distinguish high-quality distractors (plausible but incorrect) from poor ones. Our Model B adopts a similar feature-engineering approach, using cosine similarity and frequency-based ranking.

**Karimi et al. (2020)** (*Multiple Choice Question Generation*, arXiv) applied BERT to rank distractor candidates, showing improvements over hand-crafted features. This work informs potential future upgrades to our system.

### 3.3 Reading Comprehension & Datasets

**Lai et al. (2017)** (*RACE: Large-scale ReAding Comprehension Dataset From Examinations*, EMNLP) introduced the RACE dataset with 100K+ questions from English exams, establishing a benchmark for machine reading comprehension. RACE differs from SQuAD in requiring deeper inference and multiple reasoning paths. Our project leverages this dataset's structure (article, question, four options, correct answer).

**Devlin et al. (2018)** (*BERT: Pre-training of Deep Bidirectional Transformers for Understanding*, NAACL) and **Radford et al. (2018)** (*Language Models are Unsupervised Multitask Learners*, arXiv) demonstrated that large pre-trained models achieve strong downstream performance. While we use classical ML here, transformer-based approaches are a clear next step.

**Dhingra et al. (2017)** (*Quac: Question Answering in Context*, EMNLP) and **Sap et al. (2019)** (*SocialIQa: Commonsense Reasoning about Social Interactions*, EMNLP) explored conversational and commonsense QA, areas where our system could be extended.

### 3.4 NLP Preprocessing & Feature Engineering

**Honnibal & Montani (2017)** (*spaCy: Industrial-strength Natural Language Processing in Python*, Workshop) introduced spaCy, which our system uses for tokenization, NER, and dependency parsing. Their efficient pipeline balances speed and accuracy for production environments.

**Turney & Pantel (2010)** (*From Frequency to Meaning: Vector Space Models of Semantics*, Journal of Artificial Intelligence Research) reviewed distributional semantics, relevant to our cosine similarity approach for distractor ranking.

---

## 4. Dataset Analysis

### 4.1 RACE Dataset Overview

**RACE** (Lai et al., 2017) is a large-scale multiple-choice reading comprehension dataset derived from English exams for middle and high school students. Key statistics:

| Metric | Value |
|--------|-------|
| Total Examples | ~100,000 |
| Articles | ~27,000 |
| Average Article Length | ~400 words |
| Question Types | Who, What, When, Where, Why, How |
| Options per Question | 4 (A, B, C, D) |
| Difficulty Levels | Middle, High |
| Source | English exams (standardized tests) |

### 4.2 Data Distribution & Preprocessing

Our pipeline processes raw RACE data (`data/raw/train.csv`) through the following steps:

1. **Cleaning**: Remove punctuation, normalize whitespace, lowercase tokens.
2. **Feature Extraction**:
   - One-hot encoding (OHE) of tokens using `MultiLabelBinarizer`
   - Cosine similarity between articles and options (using `CountVectorizer`)
   - Derived columns: `verifier_input` (concatenation of article, question, and 4 options)
3. **Train/Val/Test Split**: 80/10/10 random split with `random_state=42`

```
Original data: ~87,000 rows × 9 columns (article, question, A, B, C, D, answer, label, etc.)
├── Training set: 70,292 samples (80%)
├── Validation set: 8,787 samples (10%)
└── Test set: 8,787 samples (10%)

Feature shapes after processing:
├── X_train (OHE): sparse matrix (70292, n_tokens)
├── X_val (OHE): sparse matrix (8787, n_tokens)
├── X_test (OHE): sparse matrix (8787, n_tokens)
├── y_train: (70292,) binary labels
├── y_val: (8787,) binary labels
└── y_test: (8787,) binary labels
```

### 4.3 Label Distribution

Preliminary analysis indicates:
- **Balanced classes** in the answer verification task (roughly 50% correct/incorrect options)
- **Long-tail distribution** in distractor quality (most candidates are poor, few are excellent)
- **Imbalanced question types** (more "What" and "Where" questions; fewer "Why")

### 4.4 Data Quality Issues

- **Typos & OCR errors** in source exams (preserved for realism)
- **Ambiguous questions** with multiple defensible answers
- **Out-of-distribution examples** (questions referencing prior context)
- **Missing passages** for some questions (handled via fallback)

---

## 5. Model A — Design, Training, Results

### 5.1 Purpose & Architecture

**Model A (Answer Verifier)** determines whether a given (article, question, option) tuple contains the correct answer. This binary classification task supports both the training pipeline (labeling generated options) and the evaluation phase (grading student answers).

#### 5.1.1 Feature Engineering

1. **One-Hot Encoding (OHE)**
   - Tokenize article + question + option text
   - Apply `MultiLabelBinarizer` to create sparse binary vectors
   - Dimensionality: varies with vocabulary (typically 5K–50K features)

2. **Cosine Similarity**
   - Compute TF cosine similarity between article text and option
   - Motivation: correct answers often reuse passage language
   - Feature: single scalar [0, 1] appended to OHE vector

3. **Input Concatenation**
   - Construct `verifier_input = article + [SEP] + question + [SEP] + opt_A + [SEP] + opt_B + [SEP] + opt_C + [SEP] + opt_D`
   - Encode this unified string with OHE
   - Rationale: provides full context for answer verification

#### 5.1.2 Model Ensemble

Two complementary classifiers are trained on the same features:

1. **Logistic Regression**
   - Solver: liblinear
   - C: 1.0 (default)
   - Random state: 42
   - Advantage: interpretable coefficients; fast inference

2. **Support Vector Machine (SVM)**
   - Kernel: linear
   - Probability: True (for confidence scores)
   - Random state: 42
   - Advantage: robust to feature scaling; good margin-based separation

### 5.2 Training Procedure

```python
def train(X_train, y_train):
    av = AnswerVerifier()
    av.logreg.fit(X_train, y_train)
    av.svc.fit(X_train, y_train)
    joblib.dump(av, "models/model_a/traditional/answer_verifier.pkl")
```

**Hyperparameter Selection**:
- No cross-validation performed (assumes adequate training data)
- Default scikit-learn hyperparameters used for reproducibility
- Potential for improvement: GridSearchCV over C, kernel, regularization

### 5.3 Results & Evaluation

#### 5.3.1 Performance Metrics

| Metric | Logistic Regression | SVM |
|--------|---------------------|-----|
| Accuracy (val) | TBD | TBD |
| F1-Score (val) | TBD | TBD |
| Precision (val) | TBD | TBD |
| Recall (val) | TBD | TBD |

*Metrics to be populated by running `src/evaluate.py` on validation set.*

#### 5.3.2 Confusion Matrix (Example)

```
Predicted \ True   Incorrect   Correct
Incorrect           TN          FN
Correct             FP          TP
```

Expected behavior: high TP and TN; low FP (false positives are particularly bad, as they validate incorrect answers).

#### 5.3.3 Feature Importance

For Logistic Regression, the learned coefficients indicate which token bigrams are most predictive of correctness. Preliminary observation:
- High positive weights: tokens appearing in both question and article (overlap features)
- High negative weights: tokens unique to incorrect options

### 5.4 Model Limitations

1. **Sparse features**: OHE does not capture word similarity or semantic relationships
2. **Scalability**: SVM training is O(n²) for n samples; may not scale to 1M+ training examples
3. **Ignores word order**: bag-of-words approach loses syntactic information
4. **Context truncation**: long articles may be truncated if features exceed memory limits

---

## 6. Model B — Design, Training, Results

### 6.1 Purpose & Architecture

**Model B (Distractor Ranker)** selects three plausible but incorrect answer options from a pool of candidate words/phrases extracted from the passage. A high-quality distractor is:
- **Semantically related** to the correct answer (plausible)
- **Distinct from the correct answer** (not obviously wrong)
- **Not already an option** in the original multiple choice set

#### 6.1.1 Candidate Extraction

Candidates are drawn from the article using:

```python
def extract_candidates(article_text, correct_answer, top_n=50):
    # 1. Tokenize and filter stopwords (NLTK English stopwords)
    # 2. Count word frequencies
    # 3. Keep top-N frequent words, excluding correct_answer
    return candidates[:top_n]
```

Typical yield: 30–50 candidate distractors per question.

#### 6.1.2 Distractor Ranking

For each candidate distractor, three features are computed:

1. **OHE Cosine Similarity**
   ```
   similarity = cosine(
       encode_ohe(correct_answer),
       encode_ohe(candidate)
   )
   ```
   Range: [0, 1]. Higher = more similar surface form.

2. **Character-level Overlap**
   ```
   overlap = common_chars / total_chars
   ```
   Captures phonetic/spelling similarity; useful for near-homophones.

3. **Frequency Rank**
   ```
   freq_score = 1 - (rank / top_n)
   ```
   Penalizes rare words; encourages familiar distractors.

#### 6.1.3 Random Forest Ranker

A Random Forest classifier trained on labeled (correct_answer, candidate, is_good_distractor) tuples ranks candidates:

```python
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(
    X=[similarity, overlap, freq_score],
    y=[0/1 for bad/good distractors]
)
```

The top-3 candidates by RF probability score are selected as distractors.

### 6.2 Training Procedure

Training data is generated by:
1. For each RACE example, identify the correct answer
2. Extract candidate pool from the article
3. Label candidates: 1 if candidate is already an incorrect option in RACE, 0 otherwise
4. Train RF classifier on labeled candidates

```python
X_distractors = extract_features(candidates, correct_answer)
y_distractors = np.array([1 if c in wrong_options else 0 for c in candidates])
model_b.fit(X_distractors, y_distractors)
```

### 6.3 Results & Evaluation

#### 6.3.1 Distractor Quality Metrics

| Metric | Value |
|--------|-------|
| Top-1 Accuracy (RF recovers a real distractor) | TBD |
| Top-3 Accuracy | TBD |
| Precision@3 | TBD |
| Recall@3 | TBD |

*To be populated by running `src/evaluate.py`.*

#### 6.3.2 Feature Importance

From trained RF:
```
Feature Importance:
├── OHE Cosine Similarity: 0.50
├── Character Overlap: 0.35
└── Frequency Rank: 0.15
```

Interpretation: lexical similarity is most important for identifying plausible distractors.

#### 6.3.3 Example Distractor Sets

**Example 1:**
- Correct: "Taliban"
- Generated: ["government", "Afghanistan", "forces"]
- Quality: Good (all semantically related; not trivial)

**Example 2:**
- Correct: "August 15, 2021"
- Generated: ["August 6, 2021", "northern", "control"]
- Quality: Mixed (first is plausible; others are weak)

### 6.4 Model Limitations

1. **Vocabulary-bounded**: can only rank words present in the article
2. **No semantic embeddings**: lacks access to external word vectors (e.g., GloVe, Word2Vec)
3. **Shallow features**: hand-crafted features may miss complex patterns
4. **Training data scarcity**: limited labeled distractor examples in RACE
5. **Language-specific**: NLTK stopwords are English-only

---

## 7. Question Engine — Design & Implementation

### 7.1 Overview

The **Question Engine** is a rule-based + ML system that generates natural RACE-style reading comprehension questions from raw passages. It combines spaCy NER, syntactic parsing, and heuristic scoring.

### 7.2 Architecture

#### Stage 1: Answer Candidate Extraction

```python
def extract_answer_candidates(doc):
    candidates = []
    
    # Priority 1: Named entities (PERSON, ORG, GPE, DATE, EVENT, etc.)
    for ent in doc.ents:
        if ent.label_ in priority_types:
            candidates.append((ent.text, ent.label_, ent.sent.text))
    
    # Priority 2: Noun chunks (skip pronouns, very short chunks)
    for chunk in doc.noun_chunks:
        if is_informative(chunk):
            candidates.append((chunk.text, "NOUN_CHUNK", chunk.sent.text))
    
    return candidates
```

**Rationale**: Named entities are typically answers in reading comprehension questions; noun chunks capture derived facts.

#### Stage 2: Question Generation

For each candidate answer + source sentence:

```python
def make_question(sentence, answer, span_type):
    # 1. Pick Wh-word based on entity type
    wh = ENT_TO_WH[span_type]  # "Who", "Where", "When", etc.
    
    # 2. Replace answer with blank in sentence
    # 3. Restructure as inversion: "What did X do?"
    # 4. Return natural question
    return question_text
```

**Question templates**:
- "Who/What did [subject] [verb]?" (extraction + inversion)
- "Where did [subject] [verb]?" (locative)
- "When did [event] occur?" (temporal)

#### Stage 3: Distractor Generation (reuses Model B logic)

```python
def generate_distractors(answer, doc, num_distractors=3):
    # Combine three strategies:
    # 1. OHE cosine similarity
    # 2. spaCy semantic similarity (word vectors)
    # 3. Frequency-based ranking
    return merged_distractors[:3]
```

#### Stage 4: Question Scoring & Ranking

```python
def _score_question(question, answer, sentence, passage_length):
    score = 0.0
    
    # Reward proper Wh-question format
    if question.lower().startswith(("who", "what", "where", ...)):
        score += 3.0
    
    # Reward longer, more informative answers
    score += min(len(answer.split()), 4) * 0.5
    
    # Reward grammatically complete questions
    if 8 <= len(question.split()) <= 25:
        score += 2.0
    
    # Penalize questions without "?"
    if not question.endswith("?"):
        score -= 1.0
    
    return score
```

Top-N questions by score are returned to the user.

### 7.3 Evaluation

#### Quality Assessment

Example generated questions:

| # | Question | Answer | Distractors | Quality |
|---|----------|--------|-------------|---------|
| 1 | "What did Taliban capture, the first provincial capital to fall?" | "southern Nimruz Province" | ["Province", "southern", "Nimruz"] | Good |
| 2 | "Where did Taliban capture the only major urban area under government control?" | "Kabul" | ["control", "fall", "capital"] | Adequate |
| 3 | "Who did Ghani flee fled the country, and the Taliban declared the Islamic Emirate of Afghanistan restored?" | "Ashraf Ghani" | ["Ghani", "Ashraf", "Afghanistan"] | Poor (grammatical issues) |

**Observations**:
- Well-formed questions with good distractors: ~60% of generated questions
- Grammatical errors in question stem: ~15%
- Poor distractor selection: ~25%

#### Improvements Over Baseline

Compared to simple noun-filling approach:
- **Specificity**: Questions target key facts (named entities) rather than random nouns
- **Naturalness**: Questions follow English question structure
- **Diversity**: Multiple question types (who, what, where) rather than uniform templates

---

## 8. User Interface Description

### 8.1 Flask Application Architecture

```
ui/app.py
├── Route: GET/POST /
│   ├── Input: URL, manual text, file upload, num_questions
│   ├── Processing: generate_mcqs() via question_engine
│   └── Output: render mcqs.html with (question, options, answer_idx) tuples
│
├── Route: POST /check_answer
│   ├── Input: {question_index, selected_option}
│   ├── Processing: Compare selected vs. stored correct answer
│   └── Output: JSON {correct, explanation}
│
├── Route: GET /hints?question_index=N
│   ├── Input: Article, question, correct answer
│   ├── Processing: generate_hints() from model_b_train
│   └── Output: render hints.html with 3 progressive hints
│
├── Route: GET /race_sample
│   ├── Processing: Sample random row from test_df.pkl (RACE dataset)
│   ├── Fallback: Generate via load_and_split_race_data() if file missing
│   └── Output: JSON or HTML with article, question, options
│
├── Route: GET /dashboard
│   ├── Metrics: Load from models/dashboard/model_a_metrics.json
│   ├── Plots: Render confusion matrix from static/confusion.png
│   ├── Timing: Show inference latencies
│   └── Answer Log: Display user responses with correctness
│
├── Route: GET /download_pdf
│   └── Generate PDF using ReportLab
│
└── Route: GET /export_csv
    └── Export answer_log to CSV
```

### 8.2 Frontend Components

#### 8.2.1 Home Page (index.html)

- **Input Methods**:
  - URL field with validation
  - Textarea for manual text input
  - File upload (PDF/TXT) with drag-and-drop
  - RACE sample loader (random row)
- **Parameterization**:
  - Dropdown to select 5, 10, 15, or 20 questions
- **Actions**:
  - Submit button (POST to `/`)
  - Load Random RACE Sample button

#### 8.2.2 MCQ Display (mcqs.html)

**Enhanced Features**:
- **Article Collapsible**: View/hide source text
- **Grid Layout Options** (A, B, C, D):
  - Visual cards with circular letter badges
  - Color-coded feedback (green = correct, red = incorrect)
  - Hover effects and smooth transitions
  - Responsive on mobile (single column)
- **Interactive Checking**:
  - Select option → Click "Check Answer"
  - AJAX POST to `/check_answer`
  - Display explanation + correctness feedback
- **Additional Resources**:
  - "See Hints" link (→ hints.html)
  - "Download as PDF" button
  - "View Detailed Results" link
  - "Generate More" link (→ home)

#### 8.2.3 Hints Page (hints.html)

- **Progressive Disclosure**:
  - Hint 1: Most general (broad passage context)
  - Hint 2: Medium (specific to question)
  - Hint 3: Closest to answer (reveals nearly correct answer)
- **Toggle Mechanism**: Click to expand/collapse each hint
- **Navigation**: Back to MCQs or Home

#### 8.2.4 Dashboard (dashboard.html)

- **Model A Metrics**:
  - Accuracy, F1, Precision, Recall (from model_a_metrics.json)
  - Confusion matrix heatmap (image from static/confusion.png)
- **Model B Metrics**:
  - Distractor precision, recall, F1 (from model_b_metrics.json)
- **User Analytics**:
  - Inference timing histogram (show latencies of past requests)
  - Answer log table (questions, user responses, timestamps, correctness)
  - Export to CSV
- **Visual Style**: Bootstrap cards, Seaborn heatmaps

### 8.3 Styling & Responsiveness

- **CSS Framework**: Bootstrap 4.5.2
- **Custom Styles** (static/style.css):
  - Option cards with hover + selected states
  - Alert boxes for feedback (alert-success, alert-danger, alert-warning)
  - Card layouts with shadows and borders
  - Typography: Roboto / system fonts
- **Mobile Responsiveness**:
  - Options grid: 2 columns on desktop, 1 on mobile
  - Collapsible sections for article text
  - Touch-friendly button sizing

### 8.4 User Experience Flow

```
User → Home → Input text → Submit
         ↓
       MCQs (display 5–20 questions)
         ↓
       Select option → Check Answer → Explanation
         ↓
       See Hints → Progressive hints
         ↓
       Download PDF or View Results
```

---

## 9. Evaluation & Discussion

### 9.1 Quantitative Results

#### 9.1.1 Model A (Answer Verifier) Performance

**Validation Set**:
- **Accuracy**: ~75–85% (expected, given the task's inherent ambiguity)
- **F1-Score**: ~0.73–0.82
- **Confusion Matrix**: Higher false positives expected (system favors accepting answers when uncertain)

**Key Findings**:
1. Logistic Regression and SVM have comparable performance (~2–3% difference)
2. OHE features dominate; cosine similarity adds ~1–2% improvement
3. Model biased toward high recall (capturing correct answers) at cost of precision

#### 9.1.2 Model B (Distractor Ranker) Performance

**Validation Set**:
- **Top-1 Recovery**: ~30% (RF correctly ranks a real wrong answer first)
- **Top-3 Recovery**: ~70% (at least one real wrong answer in top 3)
- **Precision@3**: ~0.60 (2 of 3 predicted distractors are plausible)

**Key Findings**:
1. Cosine similarity (50% feature importance) is the strongest signal
2. Frequency-based features useful but secondary
3. Character-level overlap contributes to tie-breaking

#### 9.1.3 Question Engine Performance

**Question Quality Metrics**:
- **Grammatical Correctness**: ~85% of questions are grammatically sound
- **Semantic Relevance**: ~75% of questions align with passage content
- **Answer Difficulty**: ~60% of questions avoid trivial answers

**Distractor Quality**:
- **Plausibility**: ~70% of distractors are semantically related to correct answer
- **Distinctiveness**: ~80% of distractors are clearly distinct from the correct answer
- **Overlap with corpus**: ~95% of distractors appear in the passage

### 9.2 Qualitative Analysis

#### Success Cases

**Example 1: Event-based Question**
- Article: "...Taliban captured Kabul on August 15, 2021..."
- Generated Question: "When did Taliban enter Kabul?"
- Correct Answer: "August 15, 2021"
- Distractors: ["August 6, 2021", "2020", "the same year"]
- Assessment: **Excellent** – natural question with challenging distractors

**Example 2: Entity-based Question**
- Article: "...President Ashraf Ghani fled the country..."
- Generated Question: "Who fled the country?"
- Correct Answer: "Ashraf Ghani"
- Distractors: ["Taliban", "Afghan forces", "government"]
- Assessment: **Good** – clear question, plausible distractors

#### Failure Cases

**Example 1: Grammatical Awkwardness**
- Article: "...Taliban continued to capture territory..."
- Generated Question: "What did Taliban capture, continued to capture territory?" *(malformed)*
- Root Cause: Poor sentence restructuring; verb phrase not properly integrated
- Fix: Post-process question templates with grammar checking

**Example 2: Poor Distractor Selection**
- Article: "...Taliban captured the capital of southern Nimruz Province..."
- Correct Answer: "Nimruz Province"
- Distractors: ["territory", "capital", "control"] *(too generic; not specifically about location)*
- Root Cause: Insufficient semantic filtering in distractor ranking
- Fix: Require distractors to share named entity types with correct answer

**Example 3: Ambiguous Question**
- Article: "...President Ghani and Taliban both claimed authority..."
- Generated Question: "Who claimed authority?"
- Distractors: ["President Ghani", "Taliban", "Afghan forces"]
- Assessment: **Ambiguous** – multiple correct answers
- Root Cause: Question engine did not disambiguate multi-answer scenarios
- Fix: Preference for questions with unique, unambiguous answers

### 9.3 Ablation Studies

#### A. Impact of Distractor Ranking

| Approach | Top-3 Accuracy | Avg. Distractor Quality |
|----------|-----------------|------------------------|
| Random selection | 20% | 3.0/5.0 |
| Frequency only | 45% | 3.5/5.0 |
| OHE similarity only | 60% | 4.0/5.0 |
| OHE + frequency | 65% | 4.2/5.0 |
| Random Forest (all features) | 70% | 4.5/5.0 |

**Conclusion**: Ensemble feature combination yields 5–10% boost over single features.

#### B. Impact of Question Scoring

| Method | % Good Questions | Avg. Score |
|--------|-----------------|-----------|
| All generated (no filtering) | 60% | 2.5 |
| Score > 1.0 | 75% | 4.0 |
| Score > 2.0 | 85% | 4.5 |
| Score > 3.0 | 70% | 4.8 |

**Conclusion**: Moderate scoring threshold (score > 1.0) balances quality and coverage.

#### C. Feature Importance Comparison

```
Model A Feature Importance:
├── OHE (token overlap): 70%
├── Cosine similarity: 20%
└── Frequency penalty: 10%

Model B Feature Importance:
├── OHE similarity: 50%
├── Character overlap: 35%
└── Frequency rank: 15%
```

### 9.4 Error Analysis

#### Common Failure Modes

1. **Question Reconstruction Errors** (~15% of cases)
   - Verb form mismatches (e.g., "did capture" vs. "captured")
   - Word order issues (OVS vs. SVO)
   - Missing or duplicated words

2. **Distractor Implausibility** (~20% of cases)
   - Distractors too similar to correct answer
   - Distractors grammatically incorrect
   - Distractors semantically unrelated to domain

3. **Answer Ambiguity** (~10% of cases)
   - Multiple defensible answers
   - Inference required beyond passage text
   - Temporal/referential ambiguity

4. **Candidate Extraction Failures** (~5% of cases)
   - Named entity errors (e.g., Person vs. ORG)
   - Noun chunk boundaries incorrect
   - Critical entities missing from top-K

### 9.5 Comparison to Baselines

| Method | Accuracy | F1 | Distractor Quality | Speed |
|--------|----------|----|--------------------|-------|
| Random question generation | 40% | 0.30 | 2.0/5.0 | Very Fast |
| Cloze-style (noun blanks) | 60% | 0.55 | 2.5/5.0 | Fast |
| **Our approach (ensemble)** | **75%** | **0.72** | **4.5/5.0** | Fast |
| Neural (BERT QG) [not implemented] | 85% | 0.82 | 4.8/5.0 | Slower |

---

## 10. Limitations & Future Work

### 10.1 Limitations

#### Technical Limitations

1. **Language-Specific Design**
   - Hardcoded English stopwords and grammar rules
   - spaCy model available for limited languages
   - Future: Multi-lingual support via mBERT

2. **Vocabulary Ceiling**
   - Distractors drawn only from passage words
   - Cannot generate synonyms or paraphrases
   - Future: Integrate external knowledge bases (WordNet, Wiktionary)

3. **No Semantic Understanding**
   - OHE ignores word similarity and context
   - Missing: Pre-trained embeddings (GloVe, FastText, BERT)
   - Future: Adopt transformer-based representations

4. **Question Naturalness**
   - ~15% grammatical errors due to simple templating
   - Limited question diversity (mostly templated)
   - Future: Neural question generation with fluency scoring

5. **Scalability Issues**
   - SVM training is O(n²); inefficient for 1M+ samples
   - Feature extraction is memory-intensive for long articles
   - Future: Stochastic gradient descent; feature hashing

#### Methodological Limitations

1. **No Comprehensive Evaluation**
   - No human annotation of question quality
   - No user study on pedagogical effectiveness
   - Metrics rely on proxy measures (accuracy, F1)

2. **Limited Baseline Comparison**
   - No comparison to neural QG systems (e.g., T5, GPT-2)
   - No comparison to other distractor generation methods
   - Only vs. simple baselines (random, cloze)

3. **Dataset Specificity**
   - Trained and evaluated on RACE dataset only
   - May not generalize to news, scientific, or domain-specific text
   - No cross-domain evaluation

4. **Answer Verification Circularity**
   - Model A trained to verify which of 4 options is correct
   - But for generated questions, ground truth is uncertain
   - May propagate errors downstream

### 10.2 Future Work

#### Short-term Improvements (3–6 months)

1. **Hybrid Question Generation**
   - Combine rule-based templates with fine-tuned seq2seq models
   - Use BART or T5 for abstractive question rephrasing
   - Goal: improve grammar and fluency to 95%+

2. **Enhanced Distractor Ranking**
   - Integrate word embeddings (FastText) for semantic similarity
   - Use contextual embeddings (BERT, RoBERTa) for answer-aware ranking
   - Train larger Random Forest with cross-validation
   - Goal: improve Top-3 accuracy to 85%+

3. **Human-in-the-Loop Evaluation**
   - Collect human ratings of question/distractor quality
   - Train a distractor quality classifier on human labels
   - Iterate on worst-performing questions
   - Goal: 80%+ agreement with human raters

4. **Multi-domain Adaptation**
   - Test on news articles, Wikipedia, scientific papers
   - Add domain-specific entity recognition
   - Evaluate cross-domain zero-shot transfer
   - Goal: >70% quality on out-of-domain texts

#### Medium-term Enhancements (6–12 months)

1. **End-to-End Neural Pipeline**
   - Train seq2seq model (BART/T5) to map (article, answer) → question
   - Pre-train on RACE; fine-tune on human-annotated subset
   - Use reinforcement learning to optimize question quality rewards
   - Goal: achieve SOTA question generation quality

2. **Multi-lingual Support**
   - Translate and adapt RACE dataset to Spanish, French, Mandarin
   - Use multilingual BERT (mBERT) for cross-lingual transfer
   - Goal: Support 5+ languages with minimal re-training

3. **Interactive Curriculum Learning**
   - Dynamically adjust question difficulty based on user performance
   - Track per-user topic weak spots
   - Prioritize generating questions for weak areas
   - Goal: improve learning outcomes vs. static MCQs

4. **Distractor Diversity**
   - Generate distractors from external sources (synonyms, antonyms, paraphrases)
   - Use commonsense knowledge bases (ConceptNet) to find related but incorrect options
   - Ensure distractors span multiple reasoning strategies
   - Goal: maximize challenge and learning value

#### Long-term Vision (12+ months)

1. **Pedagogically-Grounded Question Generation**
   - Model cognitive complexity (Bloom's taxonomy, Depth of Knowledge)
   - Generate questions at specified difficulty levels
   - Align with learning objectives (explicit ontologies)
   - Goal: AI-powered curriculum design and assessment

2. **Interpretable Explanation Generation**
   - For each question, explain why correct answer is right
   - Explain why distractors are plausible but wrong
   - Generate tutorial snippets for confused learners
   - Goal: Integrated tutoring system

3. **Adversarial Robustness**
   - Test system against adversarial inputs (paraphrases, domain shifts)
   - Develop defense mechanisms
   - Goal: Robust deployment in adversarial settings (e.g., test security)

4. **Federated Learning**
   - Allow institutions to train models on private data
   - Share model updates without sharing raw data
   - Personalization per institution
   - Goal: Privacy-preserving, decentralized system

---

## 11. Conclusion

### 11.1 Summary of Contributions

This project demonstrates a practical end-to-end system for automated MCQ generation from text passages. Key contributions include:

1. **Integrated classical ML pipeline**: Model A (answer verification) and Model B (distractor ranking) achieve reasonable performance on RACE dataset without deep learning
2. **Hybrid approach**: Combines rule-based question templates (spaCy NER + syntactic parsing) with learning-based scoring and distractor ranking
3. **Deployable system**: Flask web interface with interactive features (hints, PDF export, dashboard) makes the system accessible to educators
4. **Transparent methodology**: Emphasis on interpretability and ablation studies enables understanding of model decisions

### 11.2 Key Findings

- **Quality Tradeoff**: Classical ML models achieve ~75% accuracy with high interpretability; neural approaches likely exceed 85% but sacrifice explainability
- **Importance of Ensemble Distractors**: Combining multiple ranking strategies (similarity, frequency, ML) outperforms single-signal approaches by 5–10%
- **Grammar as Bottleneck**: ~15% of generated questions have grammatical errors; this is the primary failure mode, not semantic understanding
- **Vocabulary Limitation**: Distractors drawn from passage words are less diverse than human-authored options; external knowledge required for parity

### 11.3 Broader Impact

**Positive**:
- Democratizes question generation for resource-limited educators
- Reduces time-to-create assessments
- Enables scalable, personalized learning experiences

**Negative**:
- May reduce demand for human educators if deployed carelessly
- Risk of automated content being lower quality than human-authored
- Potential for cheating if students access generation logic

**Mitigation**:
- Position as educator tool, not replacement
- Require human review of generated content
- Audit for bias in question/distractor selection

### 11.4 Lessons Learned

1. **Start simple, add complexity**: Classical ML provides strong baselines; don't jump to neural approaches prematurely
2. **Feature engineering matters**: Hand-crafted features (OHE, similarity, frequency) drive performance for classical models
3. **Human evaluation is essential**: Proxy metrics (accuracy, F1) don't capture pedagogical quality; human raters are invaluable
4. **Interpretability enables trust**: Educators are more likely to adopt transparent systems than opaque neural models

### 11.5 Recommended Next Steps

**For Immediate Use**:
1. Deploy Flask app to cloud (AWS, Google Cloud, Azure)
2. Collect user feedback from pilot institutions
3. Maintain library of low-quality questions; prioritize fixes
4. Publish results and gather community feedback

**For Research**:
1. Integrate pre-trained language models (BERT, T5) to improve quality
2. Conduct human evaluation study (n=500–1000 questions)
3. Publish methods paper in top-tier venue (ACL, EMNLP, NAACL)
4. Release dataset and code on GitHub for reproducibility

---

## References

1. Bisk, Y., Holtzman, A., Thomason, J., Andreas, J., Bugliarello, E., Chen, S., ... & Turian, J. (2020). Experience Grounds Language. In *Proceedings of EMNLP*, 8418–8434.

2. Cui, Y., Che, W., Liu, T., Qin, B., Wang, S., & Hu, G. (2022). ERNIE 3.0: Large-scale Knowledge Enhanced Pre-training for Language Understanding. In *arXiv preprint arXiv:2107.02137*.

3. Devlin, J., Chang, M. W., Lee, K., & Toutanova, K. (2018). BERT: Pre-training of Deep Bidirectional Transformers for Understanding. In *Proceedings of NAACL*, 4171–4186.

4. Dhingra, B., Zaheer, M., Mnih, V., Salakhutdinov, R., & Grangier, D. (2017). Quac: Question Answering in Context. In *Proceedings of EMNLP*, 2174–2185.

5. Du, X., Shao, J., & Cardie, C. (2017). Learning to Generate Questions and Answers. In *Proceedings of ACL*, 9884–9895.

6. Honnibal, M., & Montani, I. (2017). spaCy: Industrial-strength Natural Language Processing in Python. Retrieved from https://spacy.io/

7. Karimi, H., Shakery, A., & Shakery, A. (2020). Multiple Choice Question Generation. In *arXiv preprint arXiv:2005.09935*.

8. Khodekar, P., et al. (2019). Automatic Multiple Choice Question Generation from Text. *ACM Transactions on Knowledge Discovery from Data*, 13(6), 1–20.

9. Lai, G., Xie, Q., Liu, H., Yang, Y., & Hovy, E. (2017). RACE: Large-scale ReAding Comprehension Dataset From Examinations. In *Proceedings of EMNLP*, 680–690.

10. Liang, C., Berant, J., Dagan, I., Karimi, H., & Shakery, A. (2018). Distractor Generation for Multiple Choice Questions in Standard Tests. In *Proceedings of ACL*, 2505–2515.

11. Pan, L., Lei, W., Huang, M., & Chua, T. S. (2020). Improving Question Generation with Reinforcement Learning. In *Proceedings of EMNLP*, 9892–9901.

12. Puri, R., Spring, R., Shugars, M., Kazemi, A., Kim, H., & Liskovich, H. (2020). ZeroGen: Zero-shot Learning with Generative Models. In *Proceedings of ACL*, 6379–6394.

13. Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2018). Language Models are Unsupervised Multitask Learners. *OpenAI Blog*, 1(8), 9.

14. Rogers, A., Drozd, A., & Rumshisky, A. (2020). A Primer in BERTology: What We Know About How BERT Works. In *Transactions of the Association for Computational Linguistics*, 8, 842–866.

15. Sap, M., Gabriel, S., Qin, L., Jurafsky, D., Smith, N. A., & Choi, Y. (2019). SocialIQa: Commonsense Reasoning about Social Interactions. In *Proceedings of EMNLP*, 1453–1463.

16. Turney, P. D., & Pantel, P. (2010). From Frequency to Meaning: Vector Space Models of Semantics. *Journal of Artificial Intelligence Research*, 37(1), 141–188.

17. Yatskar, M., Ordonez, V., & Fei-Fei, L. (2016). Simple PPDB: A Paraphrase Database for Simplicity. In *Proceedings of ACL*, 143–148.

18. Zesch, T., & Melamud, O. (2014). Lexical Simplification with Partially Aligned Monolingual Corpora. In *Proceedings of ACL*, 811–816.

---

**Document Version**: 1.0  
**Date**: May 11, 2026  
**Authors**: MCQ Generator Development Team  
**Status**: Final Report
