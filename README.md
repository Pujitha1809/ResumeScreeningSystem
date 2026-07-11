<div align="center">

# 📄 Resume Screening System

**ML-powered resume classifier & ATS-style job description matcher**

[![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-3.0-black?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-TF--IDF%20%2B%20KNN-orange?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Live Demo](https://img.shields.io/badge/demo-live-brightgreen?logo=render&logoColor=white)](https://resumescreeningsystem-1.onrender.com/)
[![License](https://img.shields.io/badge/license-MIT-lightgrey)](#license)

[**🚀 Live Demo**](https://resumescreeningsystem-1.onrender.com/) · [**🐛 Report a Bug**](../../issues) · [**✨ Request a Feature**](../../issues)

</div>

---

## 📌 What it does

Upload a resume (paste text, or `.txt` / `.pdf` / `.docx`) and get two tools in one:

| Mode | What you get |
|---|---|
| 🏷️ **Predict Category** | Top-5 job category predictions with confidence scores, from a TF-IDF + KNN classifier trained on **25 job categories** |
| 🎯 **Match Against JD** | An **ATS-style 0–100 match score**, matched/missing keywords, and automated **red-flag detection** (missing contact info, weak keyword overlap, no metrics, keyword stuffing, etc.) |

<div align="center">

<table>
<tr>
<td align="center" width="33%">
<img src="screenshots/menu.png" alt="Choose action menu after resume upload" width="100%"><br>
<sub><strong>Choose your action</strong></sub>
</td>
<td align="center" width="33%">
<img src="screenshots/predict-category.png" alt="Category prediction result" width="100%"><br>
<sub><strong>Category prediction</strong></sub>
</td>
<td align="center" width="33%">
<img src="screenshots/match-result.png" alt="ATS match score and red flags" width="100%"><br>
<sub><strong>JD match & red flags</strong></sub>
</td>
</tr>
</table>

</div>

---

## 📑 Table of Contents

- [How It Works](#-how-it-works)
- [Tech Stack](#-tech-stack)
- [Model Performance](#-model-performance)
- [Quickstart](#-quickstart)
- [Routes](#-routes)
- [Project Structure](#-project-structure)
- [Roadmap](#-roadmap)
- [License](#-license)

---

## 🧠 How It Works

<details open>
<summary><strong>Click to expand/collapse architecture diagram</strong></summary>

```mermaid
flowchart TD
    A[Upload Resume<br/>.txt / .pdf / .docx / paste] --> B[Extract & Clean Text]
    B --> C{Choose Mode}
    C -->|Predict Category| D[TF-IDF Vectorize]
    D --> E[KNN One-vs-Rest Classifier]
    E --> F[Top-5 Categories<br/>+ Confidence Scores]
    C -->|Match Against JD| G[Paste / Upload JD]
    G --> H[TF-IDF Cosine Similarity]
    G --> I[Keyword Extraction & Overlap]
    H --> J[Blended ATS Score 0-100]
    I --> J
    B --> K[Rule-Based Red Flag Checks]
    K --> L[Missing sections, contact info,<br/>metrics, keyword stuffing]
    J --> M[Results Page]
    L --> M
    F --> M
```

</details>

**The ATS score** is a 50/50 blend of:
- **Semantic similarity** — cosine similarity between resume and JD in TF-IDF space
- **Keyword coverage** — % of the JD's top-25 extracted keywords found in the resume

**Red flags checked automatically:**
- Missing email or phone number
- Resume too short (&lt;150 words) or too long (&gt;1200 words)
- No quantifiable metrics (numbers/%/$) found
- Missing standard sections (Experience, Education, Skills)
- Low keyword overlap (&lt;30%) with the target JD
- Possible keyword stuffing (any word repeated excessively)

---

## 🛠️ Tech Stack

<table>
<tr>
<td valign="top" width="33%">

**Backend**
- Flask 3.0
- Gunicorn (prod server)

</td>
<td valign="top" width="33%">

**ML / NLP**
- scikit-learn (TF-IDF, KNN)
- pickle model artifacts

</td>
<td valign="top" width="33%">

**File Parsing**
- pdfminer.six (PDF)
- python-docx (DOCX)

</td>
</tr>
</table>

---

## 📊 Model Performance

| Metric | Value |
|---|---|
| Classifier | One-vs-Rest KNN |
| Accuracy | **98.4%** on held-out test split |
| Categories | 25 job roles (Data Science, Java Developer, DevOps, HR, Testing, etc.) |
| Vectorization | TF-IDF |

---

## ⚡ Quickstart

```bash
# 1. Clone the repo
git clone https://github.com/Pujitha1809/ResumeScreeningSystem.git
cd ResumeScreeningSystem/resume-screening-app

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add your trained model files to model/
#    model/clf.pkl    <- trained OneVsRestClassifier(KNeighborsClassifier())
#    model/tfidf.pkl  <- fitted TfidfVectorizer

# 4. Run locally
python app.py
# → open http://127.0.0.1:5000
```

<details>
<summary><strong>Deploying to Render / Railway / Heroku</strong></summary>

<br>

This includes a `Procfile`:
```
web: gunicorn app:app
```

**Render setup:**
1. Push this folder to GitHub
2. Create a new Web Service, connect the repo
3. Build command: `pip install -r requirements.txt`
4. Start command: `gunicorn app:app`

</details>

---

## 🔌 Routes

| Method | Route | Description |
|---|---|---|
| `GET` | `/` | Upload page |
| `POST` | `/upload` | Accepts resume text/file, stores it server-side for the session |
| `GET` | `/menu` | Choose Predict Category or Match Against JD |
| `GET` | `/predict-category` | Runs classification, shows top-5 categories |
| `GET` | `/match-jd` | JD input form |
| `POST` | `/match-jd` | Computes ATS score, keyword match, and red flags |

> Resume text is kept **server-side in memory**, keyed to a small session-id cookie — no re-uploading needed when switching between modes. Restarting the server clears this store; swap `RESUME_STORE` for Redis/a DB for persistent production use.

---

## 📁 Project Structure

```
resume-screening-app/
├── app.py
├── model/
│   ├── clf.pkl          ← add your trained file
│   └── tfidf.pkl        ← add your trained file
├── templates/
│   ├── index.html
│   ├── menu.html
│   ├── result.html
│   ├── jd_form.html
│   └── match_result.html
├── static/
│   └── style.css
├── requirements.txt
├── Procfile
└── README.md
```

---

## 🗺️ Roadmap

- [ ] Swap in-memory `RESUME_STORE` for Redis (persistent sessions)
- [ ] Add downloadable PDF report of match results
- [ ] Support batch resume screening (multiple candidates vs. one JD)
- [ ] Replace hardcoded `CATEGORY_MAPPING` with a saved `LabelEncoder`

---

## 📄 License

MIT — free to use, modify, and share.

<div align="center">

**[⭐ Star this repo](../../stargazers)** if you found it useful!

</div>
