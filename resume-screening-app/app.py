import os
import re
import io
import uuid
import pickle

import numpy as np
from flask import Flask, render_template, request, redirect, url_for, session

# ---------- File parsing (optional formats) ----------
try:
    import docx  # python-docx
except ImportError:
    docx = None

try:
    from pdfminer.high_level import extract_text as pdf_extract_text
except ImportError:
    pdf_extract_text = None

try:
    from sklearn.metrics.pairwise import cosine_similarity
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
except ImportError:
    cosine_similarity = None
    ENGLISH_STOP_WORDS = set()

app = Flask(__name__)
# Needed for session cookies. Only a small session id is stored client-side;
# actual resume/JD text lives server-side in RESUME_STORE below.
app.secret_key = os.environ.get("SECRET_KEY", "dev-secret-key-change-this")

MODEL_DIR = os.path.join(os.path.dirname(__file__), "model")
CLF_PATH = os.path.join(MODEL_DIR, "clf.pkl")
TFIDF_PATH = os.path.join(MODEL_DIR, "tfidf.pkl")

# ---------- Load model artifacts ----------
clf = None
tfidf = None

if os.path.exists(CLF_PATH) and os.path.exists(TFIDF_PATH):
    with open(CLF_PATH, "rb") as f:
        clf = pickle.load(f)
    with open(TFIDF_PATH, "rb") as f:
        tfidf = pickle.load(f)
else:
    print("WARNING: clf.pkl / tfidf.pkl not found in /model. "
          "Copy your trained files there before running predictions.")

# ---------- Category mapping ----------
# Reproduces your notebook's LabelEncoder mapping (you didn't pickle the
# encoder itself, so this hardcoded dict decodes predictions back to labels,
# same as in your notebook's "Prediction" section).
CATEGORY_MAPPING = {
    15: "Java Developer", 23: "Testing", 8: "DevOps Engineer",
    20: "Python Developer", 24: "Web Designing", 12: "HR",
    13: "Hadoop", 3: "Blockchain", 10: "ETL Developer",
    18: "Operations Manager", 6: "Data Science", 22: "Sales",
    16: "Mechanical Engineer", 1: "Arts", 7: "Database",
    11: "Electrical Engineering", 14: "Health and fitness", 19: "PMO",
    4: "Business Analyst", 9: "DotNet Developer", 2: "Automation Testing",
    17: "Network Security Engineer", 21: "SAP Developer", 5: "Civil Engineer",
    0: "Advocate",
}

# ---------- Server-side storage for uploaded resume/JD text ----------
# Keyed by a session id stored in the (small) signed cookie. In-memory,
# so it resets if the server restarts -- fine for local/demo use.
# For production, swap this for Redis / a database.
RESUME_STORE = {}


def get_sid():
    if "sid" not in session:
        session["sid"] = str(uuid.uuid4())
    return session["sid"]


# ---------- Text cleaning (exact match to your notebook's cleanResume) ----------
def clean_resume(txt: str) -> str:
    cleanText = re.sub(r'http\S+\s', ' ', txt)
    cleanText = re.sub('RT|cc', ' ', cleanText)
    cleanText = re.sub(r'#\S+\s', ' ', cleanText)
    cleanText = re.sub(r'@\S+', '  ', cleanText)
    cleanText = re.sub('[%s]' % re.escape(
        """!"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"""), ' ', cleanText)
    cleanText = re.sub(r'[^\x00-\x7f]', ' ', cleanText)
    cleanText = re.sub(r'\s+', ' ', cleanText)
    return cleanText


def extract_text_from_file(file_storage) -> str:
    """Extract raw text from an uploaded .txt, .pdf, or .docx file."""
    filename = file_storage.filename.lower()

    if filename.endswith(".txt"):
        return file_storage.read().decode("utf-8", errors="ignore")

    if filename.endswith(".pdf"):
        if pdf_extract_text is None:
            raise RuntimeError("pdfminer.six not installed. Run: pip install pdfminer.six")
        file_bytes = io.BytesIO(file_storage.read())
        return pdf_extract_text(file_bytes)

    if filename.endswith(".docx"):
        if docx is None:
            raise RuntimeError("python-docx not installed. Run: pip install python-docx")
        file_bytes = io.BytesIO(file_storage.read())
        document = docx.Document(file_bytes)
        return "\n".join(p.text for p in document.paragraphs)

    raise ValueError("Unsupported file type. Please upload .txt, .pdf, or .docx")


def get_text_from_request(text_field: str, file_field: str) -> str:
    """Pull text from either a pasted-text form field or an uploaded file field."""
    pasted_text = request.form.get(text_field, "").strip()
    if pasted_text:
        return pasted_text

    uploaded_file = request.files.get(file_field)
    if uploaded_file and uploaded_file.filename:
        return extract_text_from_file(uploaded_file)

    return ""


# ---------- Category prediction ----------
def predict_category(raw_text: str):
    cleaned = clean_resume(raw_text)
    vector = tfidf.transform([cleaned])

    probabilities = clf.predict_proba(vector)[0]
    top_indices = np.argsort(probabilities)[::-1][:5]

    top_predictions = [
        {
            "category": CATEGORY_MAPPING.get(int(i), "Unknown"),
            "confidence": round(probabilities[i] * 100, 2),
        }
        for i in top_indices
    ]

    return top_predictions[0]["category"], top_predictions[0]["confidence"], top_predictions


# ---------- JD matching: ATS score + red flags ----------
_KEYWORD_RE = re.compile(
    r'(?<![a-zA-Z0-9_+#])([a-zA-Z][a-zA-Z0-9+#]*(?:\.[a-zA-Z0-9+#]+)*)(?![a-zA-Z0-9_+#])'
)


def _extract_tokens(text: str):
    """Extract lowercase whole-word tokens while preserving C++, C#, and Node.js."""
    tokens = _KEYWORD_RE.findall(text.lower())
    return [
        w for w in tokens
        if w not in ENGLISH_STOP_WORDS and (len(w) > 2 or "+" in w or "#" in w)
    ]


def extract_keywords(text: str, top_n: int = 25):
    """Naive keyword extraction: frequent, non-stopword tokens from the JD."""
    words = _extract_tokens(text)

    freq = {}
    for w in words:
        freq[w] = freq.get(w, 0) + 1

    ranked = sorted(freq.items(), key=lambda x: -x[1])
    return [w for w, _ in ranked[:top_n]]


def compute_match(resume_raw: str, jd_raw: str):
    resume_clean = clean_resume(resume_raw)
    jd_clean = clean_resume(jd_raw)

    # TF-IDF cosine similarity using the same TF-IDF space the model was trained on
    resume_vec = tfidf.transform([resume_clean])
    jd_vec = tfidf.transform([jd_clean])
    similarity = float(cosine_similarity(resume_vec, jd_vec)[0][0])

    # Keyword overlap: whole-word match on original text so C++, C#, and Node.js survive
    jd_keywords = extract_keywords(jd_raw, top_n=25)
    resume_tokens = set(_extract_tokens(resume_raw))

    matched_keywords = [kw for kw in jd_keywords if kw in resume_tokens]
    missing_keywords = [kw for kw in jd_keywords if kw not in resume_tokens]

    keyword_match_pct = (len(matched_keywords) / len(jd_keywords) * 100) if jd_keywords else 0

    # Blend TF-IDF cosine similarity + keyword coverage into one ATS-style score
    ats_score = round(0.5 * keyword_match_pct + 0.5 * (similarity * 100), 1)
    ats_score = max(0.0, min(100.0, ats_score))

    return {
        "ats_score": ats_score,
        "similarity_pct": round(similarity * 100, 1),
        "keyword_match_pct": round(keyword_match_pct, 1),
        "matched_keywords": matched_keywords,
        "missing_keywords": missing_keywords,
    }


def detect_red_flags(resume_raw: str, match_data: dict):
    flags = []
    word_count = len(resume_raw.split())

    if not re.search(r'[\w\.-]+@[\w\.-]+\.\w+', resume_raw):
        flags.append("No email address found — recruiters and ATS systems need a way to contact you.")

    if not re.search(r'(\+?\d[\d\-\s\(\)]{8,}\d)', resume_raw):
        flags.append("No phone number detected.")

    if word_count < 150:
        flags.append(f"Resume looks short ({word_count} words) — may lack enough detail for ATS keyword matching.")
    elif word_count > 1200:
        flags.append(f"Resume is quite long ({word_count} words) — many ATS parsers and recruiters skim, so trim if possible.")

    if not re.search(r'\d', resume_raw):
        flags.append("No numbers/metrics found — quantifying achievements (%, $, counts) improves ATS and recruiter impact.")

    lower = resume_raw.lower()
    for section in ["experience", "education", "skills"]:
        if section not in lower:
            flags.append(f"Couldn't find a clear '{section.capitalize()}' section — ATS parsers rely on standard section headers.")

    if match_data["keyword_match_pct"] < 30:
        flags.append(f"Only {match_data['keyword_match_pct']}% of key job-description terms were found in the resume — consider tailoring it more closely to this JD.")

    if match_data["similarity_pct"] < 15:
        flags.append("Overall content similarity to the job description is low — this resume may not be a strong match for this specific role.")

    # crude keyword-stuffing check: any single word appearing excessively often
    words = re.findall(r'\b[a-zA-Z]{3,}\b', lower)
    if words:
        from collections import Counter
        common = Counter(words).most_common(1)[0]
        if common[1] > max(15, word_count * 0.05):
            flags.append(f"The word \"{common[0]}\" appears unusually often ({common[1]}x) — could look like keyword stuffing to an ATS.")

    return flags


# ---------- Routes ----------
@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():
    if clf is None or tfidf is None:
        return render_template(
            "result.html",
            error="Model not loaded. Add clf.pkl and tfidf.pkl to the /model folder."
        )

    try:
        raw_text = get_text_from_request("resume_text", "resume_file")

        if not raw_text.strip():
            return render_template("index.html", error="Please paste resume text or upload a file.")

        sid = get_sid()
        RESUME_STORE[sid] = {"resume_raw": raw_text}

        preview = raw_text.strip()[:400] + ("..." if len(raw_text.strip()) > 400 else "")
        return render_template("menu.html", preview=preview)

    except Exception as e:
        return render_template("index.html", error=f"Couldn't read that file: {e}")


@app.route("/menu", methods=["GET"])
def menu():
    sid = get_sid()
    stored = RESUME_STORE.get(sid)
    if not stored:
        return redirect(url_for("index"))

    raw_text = stored["resume_raw"].strip()
    preview = raw_text[:400] + ("..." if len(raw_text) > 400 else "")
    return render_template("menu.html", preview=preview)


@app.route("/predict-category", methods=["GET"])
def predict_category_route():
    sid = get_sid()
    stored = RESUME_STORE.get(sid)
    if not stored:
        return redirect(url_for("index"))

    try:
        category, confidence, top_predictions = predict_category(stored["resume_raw"])
        return render_template(
            "result.html",
            category=category,
            confidence=confidence,
            top_predictions=top_predictions,
        )
    except Exception as e:
        return render_template("result.html", error=f"Something went wrong: {e}")


@app.route("/match-jd", methods=["GET"])
def match_jd_form():
    sid = get_sid()
    if sid not in RESUME_STORE:
        return redirect(url_for("index"))
    return render_template("jd_form.html")


@app.route("/match-jd", methods=["POST"])
def match_jd():
    sid = get_sid()
    stored = RESUME_STORE.get(sid)
    if not stored:
        return redirect(url_for("index"))

    if cosine_similarity is None:
        return render_template("match_result.html", error="scikit-learn is not installed correctly.")

    try:
        jd_raw = get_text_from_request("jd_text", "jd_file")
        if not jd_raw.strip():
            return render_template("jd_form.html", error="Please paste a job description or upload a file.")

        match_data = compute_match(stored["resume_raw"], jd_raw)
        red_flags = detect_red_flags(stored["resume_raw"], match_data)

        return render_template(
            "match_result.html",
            ats_score=match_data["ats_score"],
            similarity_pct=match_data["similarity_pct"],
            keyword_match_pct=match_data["keyword_match_pct"],
            matched_keywords=match_data["matched_keywords"],
            missing_keywords=match_data["missing_keywords"],
            red_flags=red_flags,
        )

    except Exception as e:
        return render_template("match_result.html", error=f"Something went wrong: {e}")


if __name__ == "__main__":
    app.run(debug=True)
