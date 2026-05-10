from pathlib import Path
import csv
import json
import random
import time
from datetime import datetime, timezone
from io import BytesIO, StringIO

from flask import Flask, g, render_template, request, send_file, session, url_for, redirect, jsonify
from flask_bootstrap import Bootstrap
import spacy
import joblib
import pandas as pd
from collections import Counter
from PyPDF2 import PdfReader
import requests
from bs4 import BeautifulSoup
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from sklearn.linear_model import LogisticRegression
from src.model_a_train import AnswerVerifier, generate_questions
from src.model_b_train import rank_distractors, generate_hints
from question_engine import generate_race_style_mcqs

_ROOT = Path(__file__).resolve().parent.parent
app = Flask(
    __name__,
    template_folder=str(_ROOT / "templates"),
    static_folder=str(_ROOT / "static"),
)
app.secret_key = 'your_secret_key'
Bootstrap(app)

# Load spaCy model with word vectors (using medium model for vectors)
nlp = spacy.load("en_core_web_md")

# ---------------------------
# Load saved sklearn verifier model and OHE encoder
# ---------------------------
try:
    verifier = joblib.load(_ROOT / "models/model_a/traditional/lr_model.pkl")
except Exception as e:
    print(f"Warning: could not load verifier model: {e}")
    verifier = None

try:
    ohe_encoder = joblib.load(_ROOT / "models/model_a/traditional/ohe_encoder.pkl")
except Exception as e:
    print(f"Warning: could not load OHE encoder: {e}")
    ohe_encoder = None


# ---------------------------
# Dashboard: metrics files, inference timing, answer log, confusion plot
# ---------------------------
_DASH_METRICS_DIR = _ROOT / "models" / "dashboard"
_MODEL_A_METRICS_PATH = _DASH_METRICS_DIR / "model_a_metrics.json"
_MODEL_B_METRICS_PATH = _DASH_METRICS_DIR / "model_b_metrics.json"
_CONFUSION_PNG = _ROOT / "static" / "confusion.png"
_MAX_INFERENCE_ROWS = 150
_MAX_ANSWER_LOG_ROWS = 500

_DEFAULT_MODEL_A = {
    "accuracy": 0.0,
    "f1": 0.0,
    "precision": 0.0,
    "recall": 0.0,
    "confusion_matrix": [[1, 0], [0, 1]],
}
_DEFAULT_MODEL_B = {
    "distractor_precision": 0.0,
    "distractor_recall": 0.0,
    "distractor_f1": 0.0,
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _record_inference(route_label: str, elapsed_s: float) -> None:
    rows = session.get("inference_times", [])
    rows.append(
        {
            "route": route_label,
            "seconds": round(elapsed_s, 4),
            "timestamp": _utc_now_iso(),
        }
    )
    session["inference_times"] = rows[-_MAX_INFERENCE_ROWS:]
    session.modified = True


def _load_json_metrics(path: Path, defaults: dict) -> dict:
    try:
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"Warning: could not load metrics from {path}: {e}")
    return defaults.copy()


def _get_model_a_metrics() -> dict:
    base = _load_json_metrics(_MODEL_A_METRICS_PATH, _DEFAULT_MODEL_A)
    override = session.get("model_a_metrics")
    if isinstance(override, dict):
        return {**base, **override}
    return base


def _get_model_b_metrics() -> dict:
    base = _load_json_metrics(_MODEL_B_METRICS_PATH, _DEFAULT_MODEL_B)
    override = session.get("model_b_metrics")
    if isinstance(override, dict):
        return {**base, **override}
    return base


def _ensure_confusion_png(model_a: dict) -> bool:
    """Write static/confusion.png from confusion_matrix in metrics using seaborn."""
    cm = model_a.get("confusion_matrix")
    if not isinstance(cm, list) or len(cm) < 2:
        return False
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns

        need_write = not _CONFUSION_PNG.is_file()
        if not need_write and _MODEL_A_METRICS_PATH.is_file():
            need_write = (
                _MODEL_A_METRICS_PATH.stat().st_mtime > _CONFUSION_PNG.stat().st_mtime
            )
        if not need_write:
            return True

        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            ax=ax,
            xticklabels=["Pred 0", "Pred 1"],
            yticklabels=["True 0", "True 1"],
        )
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")
        fig.tight_layout()
        _CONFUSION_PNG.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(_CONFUSION_PNG, dpi=120)
        plt.close(fig)
        return True
    except Exception as e:
        print(f"Warning: could not save confusion matrix plot: {e}")
        return False


def _append_answer_log(question: str, user_answer: str, correct: bool) -> None:
    log = session.get("answer_log", [])
    log.append(
        {
            "question": (question or "")[:2000],
            "user_answer": user_answer,
            "correct": bool(correct),
            "timestamp": _utc_now_iso(),
        }
    )
    session["answer_log"] = log[-_MAX_ANSWER_LOG_ROWS:]
    session.modified = True


@app.before_request
def _request_timer_start():
    g._req_start = time.perf_counter()


@app.after_request
def _request_timer_stop(response):
    if request.endpoint in (None, "static"):
        return response
    start = getattr(g, "_req_start", None)
    if start is not None:
        _record_inference(request.endpoint or "unknown", time.perf_counter() - start)
    return response


# ---------------------------
# spaCy-based helper functions (unchanged)
# ---------------------------
def preprocess_text(text):
    """Split the text into sentences using spaCy."""
    doc = nlp(text)
    sentences = [sent.text for sent in doc.sents]
    return sentences


def find_similar_words(word, num_similar=3):
    """Find similar words using spaCy word vectors.
       Returns placeholder distractors if no vector is available."""
    word_token = nlp.vocab[word] if word in nlp.vocab else None
    if not word_token or not word_token.has_vector:
        return ["[Distractor]"] * num_similar

    similarities = []
    for token in nlp.vocab:
        if token.is_alpha and token.has_vector and token != word_token:
            similarity = word_token.similarity(token)
            similarities.append((token.text, similarity))
    similarities.sort(key=lambda x: x[1], reverse=True)
    return [w for w, sim in similarities[:num_similar]]


# ---------------------------
# sklearn-based MCQ Generation
# ---------------------------
def generate_mcqs(text, num_questions=5):
    """
    Generate MCQs using the question_engine (RACE-style, high quality).
    Returns list of (question_stem, answer_choices, correct_label) tuples.
    """
    if not text or len(text.strip()) < 50:
        return []
    
    try:
        # Use the RACE-style question engine
        mcq_dicts = generate_race_style_mcqs(text, num_questions=num_questions)
        
        # Convert to legacy format (stem, choices, correct_label)
        result = []
        for mcq_dict in mcq_dicts:
            stem = mcq_dict.get('question', '')
            options = mcq_dict.get('options', [])
            answer = mcq_dict.get('answer', '')
            answer_idx = mcq_dict.get('answer_idx', 0)
            correct_label = chr(65 + answer_idx)  # A, B, C, D
            result.append((stem, options, correct_label))
        
        return result
    except Exception as e:
        print(f"question_engine failed: {e}")
        return []


# ---------------------------
# Functions for File and URL Processing and PDF Generation
# ---------------------------
def process_pdf(file):
    text = ""
    pdf_reader = PdfReader(file)
    for page_num in range(len(pdf_reader.pages)):
        page_text = pdf_reader.pages[page_num].extract_text()
        text += page_text
    return text


def process_url(url):
    try:
        response = requests.get(url)
        soup = BeautifulSoup(response.text, 'html.parser')
        # Remove unwanted elements
        for script in soup(['script', 'style', 'header', 'footer', 'nav']):
            script.decompose()
        return soup.get_text(separator='\n')
    except Exception as e:
        print(f"Error processing URL: {e}")
        return ""


def draw_multiline_text(pdf, text, x, y, max_width):
    """Draw text on the PDF canvas, wrapping it if it exceeds max_width."""
    lines = []
    words = text.split(" ")
    current_line = ""
    for word in words:
        test_line = f"{current_line} {word}".strip()
        if pdf.stringWidth(test_line, "Helvetica", 12) <= max_width:
            current_line = test_line
        else:
            lines.append(current_line)
            current_line = word
    if current_line:
        lines.append(current_line)
    for line in lines:
        pdf.drawString(x, y, line)
        y -= 14  # Move down for the next line
    return y


# ---------------------------
# Flask Routes
# ---------------------------
@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        text = ""
        # Check if URL is provided
        if 'url' in request.form and request.form['url']:
            url = request.form['url']
            text = process_url(url)
        # Check if manual text is provided
        elif 'manual_text' in request.form and request.form['manual_text']:
            text = request.form['manual_text']
        # Check if files were uploaded
        elif 'files[]' in request.files:
            files = request.files.getlist('files[]')
            for file in files:
                if file.filename.endswith('.pdf'):
                    text += process_pdf(file)
                elif file.filename.endswith('.txt'):
                    text += file.read().decode('utf-8')

        num_questions = int(request.form['num_questions'])
        mcqs = generate_mcqs(text, num_questions=num_questions)
        mcqs_with_index = [(i + 1, mcq) for i, mcq in enumerate(mcqs)]
        session['mcqs'] = mcqs_with_index
        session['article_text'] = text
        return render_template('mcqs.html', mcqs=mcqs_with_index, article_text=text)
    return render_template('index.html')


@app.route('/result')
def result():
    mcqs = session.get('mcqs', [])
    return render_template('result.html', mcqs=mcqs)


@app.route('/download_pdf')
def download_pdf():
    mcqs = session.get('mcqs', [])
    if not mcqs:
        return "No MCQs to download.", 400

    buffer = BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=letter)
    width, height = letter
    pdf.setFont("Helvetica", 12)

    y_position = height - 40
    margin = 30
    max_width = width - 2 * margin

    for index, mcq in mcqs:
        question, choices, correct_answer = mcq
        y_position = draw_multiline_text(pdf, f"Q{index}: {question}?", margin, y_position, max_width)
        options = ['A', 'B', 'C', 'D']
        for i, choice in enumerate(choices):
            y_position = draw_multiline_text(pdf, f"{options[i]}: {choice}", margin + 20, y_position, max_width)
        pdf.drawString(margin + 20, y_position, f"Correct Answer: {correct_answer}")
        y_position -= 20
        if y_position < 50:
            pdf.showPage()
            pdf.setFont("Helvetica", 12)
            y_position = height - 40

    pdf.save()
    buffer.seek(0)
    return send_file(buffer, as_attachment=True, download_name='mcqs.pdf', mimetype='application/pdf')


def _load_random_race_sample():
    """Return sample dict or (None, error_message)."""
    try:
        test_df_path = _ROOT / "data" / "processed" / "test_df.pkl"
        if test_df_path.is_file():
            test_df = pd.read_pickle(test_df_path)
        else:
            # fallback: try to create test split from raw data using preprocessing
            try:
                from src.preprocessing import load_and_split_race_data

                _ROOT.joinpath("data", "processed").mkdir(parents=True, exist_ok=True)
                _, _, test_df = load_and_split_race_data()
                try:
                    test_df.to_pickle(test_df_path)
                except Exception:
                    # non-fatal: continue without caching
                    pass
            except Exception:
                return None, (
                    "test_df.pkl not found and could not create test split. "
                    "Run preprocessing first (python -m src.preprocessing --quick)."
                )
    except Exception as e:
        return None, f"Could not load test split: {e}"

    row = test_df.sample(1).iloc[0]
    sample = {
        "article": str(row.get("article", "")),
        "question": str(row.get("question", "")),
        "option_a": str(row.get("A", "")),
        "option_b": str(row.get("B", "")),
        "option_c": str(row.get("C", "")),
        "option_d": str(row.get("D", "")),
        "correct_answer": str(row.get("answer", "")),
    }
    return sample, None


@app.route('/race_sample')
def race_sample():
    """Random row from test_df.pkl. JSON for AJAX (Accept: application/json or ?format=json)."""
    sample, err = _load_random_race_sample()
    wants_json = (
        request.args.get("format") == "json"
        or request.headers.get("Accept", "").startswith("application/json")
    )
    if wants_json:
        if err:
            return jsonify({"error": err}), 404
        return jsonify(sample)
    if err:
        return render_template("race_sample.html", error=err, sample=None)
    return render_template("race_sample.html", sample=sample, error=None)


@app.route('/check_answer', methods=['POST'])
def check_answer():
    """Compare user's selected option (A–D) with session MCQs for question_index (1-based)."""
    data = request.get_json(silent=True) or {}
    q_idx = data.get("question_index")
    selected = str(data.get("selected", "")).strip().upper()

    if q_idx is None or selected not in ("A", "B", "C", "D"):
        return jsonify({"error": "question_index and selected (A–D) are required."}), 400

    try:
        q_idx = int(q_idx)
    except (TypeError, ValueError):
        return jsonify({"error": "question_index must be an integer."}), 400

    mcqs = session.get("mcqs", [])
    for idx, mcq in mcqs:
        if idx != q_idx:
            continue
        stem, choices, correct_label = mcq
        correct_label = str(correct_label).strip().upper()
        ci = ord(correct_label) - ord("A")
        if not (0 <= ci < len(choices)):
            return jsonify({"error": "Invalid stored MCQ."}), 500
        correct_text = choices[ci]
        is_correct = selected == correct_label
        si = ord(selected) - ord("A")
        user_text = choices[si] if 0 <= si < len(choices) else ""

        if is_correct:
            explanation = (
                f"Correct. Option {correct_label} ({correct_text}) fits the question "
                f"based on the passage."
            )
        else:
            explanation = (
                f"Incorrect. You chose {selected}"
                + (f" ({user_text})" if user_text else "")
                + f". The correct answer is {correct_label}: {correct_text}."
            )

        q_preview = (stem or "")[:500]
        _append_answer_log(
            question=q_preview,
            user_answer=f"{selected}" + (f" ({user_text})" if user_text else ""),
            correct=is_correct,
        )

        return jsonify(
            {
                "correct": is_correct,
                "correct_label": correct_label,
                "correct_text": correct_text,
                "selected": selected,
                "selected_text": user_text,
                "explanation": explanation,
            }
        )

    return jsonify({"error": "Question not found in session."}), 404


@app.route('/hints', methods=['GET', 'POST'])
def hints():
    """Hints UI + JSON API. GET ?question_index= uses session article + MCQ stem/answer."""

    def _hint_payload_from_list(hint_list):
        while len(hint_list) < 3:
            hint_list.append("")
        return {"hint1": hint_list[0], "hint2": hint_list[1], "hint3": hint_list[2]}

    if request.method == 'GET':
        q_idx = request.args.get("question_index", type=int)
        if q_idx is not None:
            article_text = session.get("article_text", "")
            mcqs = session.get("mcqs", [])
            if not article_text.strip():
                return render_template(
                    "hints.html",
                    hints=None,
                    error="No passage in session. Generate MCQs from the home page first.",
                    question_index=q_idx,
                    reveal_label=None,
                    reveal_text=None,
                    question_stem=None,
                )
            for idx, mcq in mcqs:
                if idx != q_idx:
                    continue
                stem, choices, correct_label = mcq
                correct_label = str(correct_label).strip().upper()
                ci = ord(correct_label) - ord("A")
                correct_text = choices[ci] if 0 <= ci < len(choices) else ""
                try:
                    hint_list = generate_hints(article_text, stem, correct_text)
                except Exception as e:
                    return render_template(
                        "hints.html",
                        hints=None,
                        error=f"Hint generation failed: {e}",
                        question_index=q_idx,
                        reveal_label=correct_label,
                        reveal_text=correct_text,
                        question_stem=stem,
                    )
                hint_payload = _hint_payload_from_list(hint_list)
                return render_template(
                    "hints.html",
                    hints=hint_payload,
                    error=None,
                    question_index=q_idx,
                    reveal_label=correct_label,
                    reveal_text=correct_text,
                    question_stem=stem,
                )
            return render_template(
                "hints.html",
                hints=None,
                error="Question not found in session.",
                question_index=q_idx,
                reveal_label=None,
                reveal_text=None,
                question_stem=None,
            )
        return render_template(
            "hints.html",
            hints=None,
            error=None,
            question_index=None,
            reveal_label=None,
            reveal_text=None,
            question_stem=None,
        )

    # Collect inputs from either JSON body or form POST
    if request.is_json:
        data           = request.get_json(force=True)
        article_text   = data.get("article_text", "")
        question_text  = data.get("question_text", "")
        correct_answer = data.get("correct_answer", "")
    else:
        article_text   = request.form.get("article_text", "")
        question_text  = request.form.get("question_text", "")
        correct_answer = request.form.get("correct_answer", "")

    if not article_text.strip():
        error_msg = "article_text is required."
        if request.is_json:
            return jsonify({"error": error_msg}), 400
        return render_template(
            "hints.html",
            hints=None,
            error=error_msg,
            question_index=None,
            reveal_label=None,
            reveal_text=None,
            question_stem=None,
        )

    try:
        hint_list = generate_hints(article_text, question_text, correct_answer)
    except Exception as e:
        error_msg = f"Hint generation failed: {e}"
        if request.is_json:
            return jsonify({"error": error_msg}), 500
        return render_template(
            "hints.html",
            hints=None,
            error=error_msg,
            question_index=None,
            reveal_label=None,
            reveal_text=None,
            question_stem=question_text or None,
        )

    while len(hint_list) < 3:
        hint_list.append("")
    hint_payload = {
        "hint1": hint_list[0],
        "hint2": hint_list[1],
        "hint3": hint_list[2],
    }

    if request.is_json:
        return jsonify(hint_payload)

    return render_template(
        "hints.html",
        hints=hint_payload,
        error=None,
        question_index=None,
        reveal_label=None,
        reveal_text=(correct_answer or None),
        question_stem=(question_text or None),
    )


@app.route("/dashboard")
def dashboard():
    model_a = _get_model_a_metrics()
    model_b = _get_model_b_metrics()
    has_cm = _ensure_confusion_png(model_a)
    inference_times = list(reversed(session.get("inference_times", [])[-80:]))
    answer_log = list(reversed(session.get("answer_log", [])[-100:]))
    return render_template(
        "dashboard.html",
        model_a=model_a,
        model_b=model_b,
        has_confusion_matrix=has_cm,
        inference_times=inference_times,
        answer_log=answer_log,
    )


@app.route("/export_csv")
def export_csv():
    buf = StringIO()
    writer = csv.writer(buf)
    writer.writerow(["question", "user_answer", "correct", "timestamp"])
    for row in session.get("answer_log", []):
        writer.writerow(
            [
                row.get("question", ""),
                row.get("user_answer", ""),
                "yes" if row.get("correct") else "no",
                row.get("timestamp", ""),
            ]
        )
    out = BytesIO(buf.getvalue().encode("utf-8-sig"))
    out.seek(0)
    return send_file(
        out,
        as_attachment=True,
        download_name="answer_log.csv",
        mimetype="text/csv",
    )


if __name__ == '__main__':
    import os
    port = int(os.environ.get("PORT", 10000))
    app.run(host='0.0.0.0', port=port, debug=True)