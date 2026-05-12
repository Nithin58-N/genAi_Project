import os
import re
from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename
import pdfplumber

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB

os.makedirs(UPLOAD_FOLDER, exist_ok=True)


def extract_text_from_pdf(filepath: str) -> tuple[str, int]:
    """Extract all text from a PDF. Returns (text, page_count)."""
    text_parts = []
    with pdfplumber.open(filepath) as pdf:
        page_count = len(pdf.pages)
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)
    return "\n".join(text_parts), page_count


def extractive_summary(text: str, num_sentences: int = 8) -> str:
    """
    Simple extractive summarization — no ML model needed.
    Scores sentences by keyword frequency and picks the top ones.
    """
    # Clean up whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    # Split into sentences
    sentences = re.split(r'(?<=[.!?])\s+', text)
    sentences = [s.strip() for s in sentences if len(s.split()) > 6]

    if not sentences:
        return "Could not extract meaningful sentences from this document."

    if len(sentences) <= num_sentences:
        return " ".join(sentences)

    # Build word frequency table (ignore common stop words)
    stop_words = {
        "the","a","an","and","or","but","in","on","at","to","for","of",
        "with","by","from","is","are","was","were","be","been","being",
        "have","has","had","do","does","did","will","would","could","should",
        "may","might","shall","this","that","these","those","it","its",
        "as","if","then","than","so","yet","both","either","not","no",
        "nor","just","also","about","into","through","during","before",
        "after","above","below","between","each","more","most","other",
        "some","such","only","own","same","too","very","can","i","we",
        "you","he","she","they","their","our","your","his","her","which",
        "who","whom","what","when","where","how","all","any","few","up"
    }

    words = re.findall(r'\b[a-zA-Z]{3,}\b', text.lower())
    freq = {}
    for word in words:
        if word not in stop_words:
            freq[word] = freq.get(word, 0) + 1

    # Score each sentence
    scores = []
    for i, sentence in enumerate(sentences):
        sentence_words = re.findall(r'\b[a-zA-Z]{3,}\b', sentence.lower())
        score = sum(freq.get(w, 0) for w in sentence_words if w not in stop_words)
        # Slightly boost sentences near the beginning (intro) and end (conclusion)
        if i < len(sentences) * 0.2:
            score *= 1.3
        elif i > len(sentences) * 0.8:
            score *= 1.1
        scores.append((score, i, sentence))

    # Pick top sentences and sort by original order
    top = sorted(scores, key=lambda x: x[0], reverse=True)[:num_sentences]
    top = sorted(top, key=lambda x: x[1])

    return " ".join(s for _, _, s in top)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/summarize", methods=["POST"])
def summarize():
    if "pdf" not in request.files:
        return jsonify({"error": "No file uploaded."}), 400

    file = request.files["pdf"]
    if file.filename == "":
        return jsonify({"error": "No file selected."}), 400

    if not file.filename.lower().endswith(".pdf"):
        return jsonify({"error": "Only PDF files are supported."}), 400

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(filepath)

    try:
        text, page_count = extract_text_from_pdf(filepath)

        if not text.strip():
            return jsonify({
                "error": "Could not extract text from this PDF. "
                         "It may be a scanned or image-based document."
            }), 422

        summary = extractive_summary(text, num_sentences=8)
        return jsonify({"summary": summary, "pages": page_count})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

    finally:
        if os.path.exists(filepath):
            os.remove(filepath)


if __name__ == "__main__":
    app.run(debug=True)
