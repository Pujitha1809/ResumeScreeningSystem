# Resume Screening System — Flask App

A simple web app that predicts a job category for a resume using a trained
TF-IDF + classifier pipeline.

## Setup

1. **Add your trained model files** to the `model/` folder:
   - `model/clf.pkl` — your trained `OneVsRestClassifier(KNeighborsClassifier())`
   - `model/tfidf.pkl` — your fitted `TfidfVectorizer`

   No `encoder.pkl` is needed — `app.py` already has the `CATEGORY_MAPPING`
   dict from your notebook baked in, which converts predicted numbers back
   to category names exactly the way your notebook's "Prediction" section does.

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run locally**
   ```bash
   python app.py
   ```
   Visit `http://127.0.0.1:5000` in your browser.

## How it works

1. **Upload** a resume (paste text or upload `.txt`/`.pdf`/`.docx`) on the home page.
2. You land on a **menu page** with two options:
   - **Predict Category** — classifies the resume using your trained
     TF-IDF + KNN model (top-5 category breakdown, same as your notebook).
   - **Match Against Job Description** — paste or upload a JD, and get:
     - **ATS Match Score** (0–100%) — a blend of TF-IDF content similarity
       and keyword coverage
     - **Matched / missing keywords** — key terms from the JD found (or not
       found) in the resume
     - **Red flags** — missing contact info, no quantifiable metrics, missing
       standard sections (Experience/Education/Skills), resume too short/long,
       weak keyword overlap, possible keyword stuffing, etc.

The uploaded resume is kept server-side in memory for your browser session
(via a small session-id cookie) so you can jump between "Predict Category"
and "Match Against Job Description" without re-uploading. Restarting the
Flask server clears this in-memory store — for a persistent/production setup,
swap `RESUME_STORE` (in `app.py`) for Redis or a database.

## Important: match your training preprocessing

If your notebook's cleaning function differs from the one in `app.py`
(e.g., you also did stemming/lemmatization, or removed stopwords with NLTK),
copy that exact function into `app.py` so the app preprocesses new resumes
the same way the model was trained on.

## Deployment

This includes a `Procfile` for Render/Railway/Heroku-style deployment:
```
web: gunicorn app:app
```

Steps (Render example):
1. Push this folder to GitHub.
2. Create a new Web Service on Render, connect the repo.
3. Build command: `pip install -r requirements.txt`
4. Start command: `gunicorn app:app`

## Folder Structure

```
resume-screening-app/
├── app.py
├── model/
│   ├── clf.pkl          <- add your file
│   ├── tfidf.pkl        <- add your file
│   └── encoder.pkl      <- optional
├── templates/
│   ├── index.html
│   └── result.html
├── static/
│   └── style.css
├── requirements.txt
├── Procfile
└── README.md
```
