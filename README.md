# THREATIX AI

AI-powered phishing and malicious-URL detection with **three independent ML engines**, a user dashboard and an admin console.
Built with Python, Streamlit, scikit-learn, Plotly and SQLite, with optional Google Gemini explanations.

> Results are probabilistic. A "safe" result is never a guarantee, and URLs are inspected statically (never opened).

## Features

| Engine | Input | Method | Output |
|---|---|---|---|
| Email | Email / message text | Text normalisation + TF-IDF (1-2 grams), Logistic Regression / Naive Bayes / Linear SVM | Phishing, Suspicious, Legitimate |
| URL features | A URL | Numerical features extracted from the URL, Logistic Regression / Random Forest / Gradient Boosting | Phishing, Legitimate |
| Malicious URL | A raw URL | Character n-gram TF-IDF + structural features, Logistic Regression / Naive Bayes / Linear SVM | Benign, Phishing, Defacement, Malware |

- **User dashboard:** Email Scanner (paste or upload `.txt` / `.eml`), URL Scanner, Link Analyzer (up to 20 links), recent scans, threat statistics, security tips, light/dark theme.
- **Admin console:** KPIs from stored scans, system status, scan history, analytics, model training and metrics, settings.
- **Explainability:** rule-based indicators, flagged phrases, influential terms (linear models), recommended action.
- **Gemini (optional):** only explains the ML result and never changes it. A built-in explanation is used if no key is set or the call fails.
- **Privacy:** no message text is stored by default; all history can be deleted.
- The engines never share data or models. If one is missing, the others keep working. When both URL engines run, their results are shown separately and any disagreement is explained.

## Project structure

```
THREATIX/
  app.py            user dashboard and admin console
  model.py          datasets, training, prediction, indicators, Gemini
  database.py       scan history (SQLite)
  config.py         paths and settings
  requirements.txt  .env  .gitignore  README.md
  assets/           logo.png
  dataset/          phishing_emails.csv, phishing_url_features.csv, malicious_urls.csv
  models/           email_model.pkl, url_features_model.pkl, malicious_url_model.pkl
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Open `http://localhost:8501`. If `models/` is empty, open **Model Intelligence** (admin) and press **Train / retrain** for each engine.

### Environment variables (`.env`)

| Variable | Purpose |
|---|---|
| `GEMINI_API_KEY` | Optional. Enables AI explanations |
| `GEMINI_MODEL` | Optional. Default `gemini-2.5-flash` |
| `ADMIN_PASSWORD` | Required for the admin console. There is no default password |
| `ADMIN_NAME` | Name shown in the admin console |
| `MAX_TRAIN_ROWS` | Optional cap on training rows (default 150000) |

Never commit `.env`.

### Admin console

Open `http://localhost:8501/?admin=1` and sign in with `ADMIN_PASSWORD`. Without a password set, admin access stays disabled.

## Datasets

| Engine | Kaggle dataset | File in `dataset/` |
|---|---|---|
| Email | [naserabdullahalam/phishing-email-dataset](https://www.kaggle.com/datasets/naserabdullahalam/phishing-email-dataset) | `phishing_emails.csv` |
| URL features | [elifzelik/phishing-url-features-dataset](https://www.kaggle.com/datasets/elifzelik/phishing-url-features-dataset) | `phishing_url_features.csv` |
| Malicious URL | [sid321axn/malicious-urls-dataset](https://www.kaggle.com/datasets/sid321axn/malicious-urls-dataset) | `malicious_urls.csv` |

File names must contain `email`, `feature` and `malicious`. `.csv.gz` files are also supported.

**Sample files used in this repository** (the full datasets are too large for GitHub):

| File | Rows | Size | Preparation |
|---|---|---|---|
| `phishing_emails.csv` | 60,000 | about 36 MB | Duplicate texts and conflicting-label texts removed; each email cut to about 1,000 characters; stratified sample |
| `phishing_url_features.csv` | 60,000 | about 22 MB | Duplicate URLs (ignoring scheme, `www.`, trailing `/`) and identical feature rows removed; all 76 columns kept; stratified sample |
| `malicious_urls.csv` | 60,001 | about 4 MB | Duplicate URLs removed; URLs with conflicting labels removed; stratified sample |

Labels: email `1` = phishing, `0` = legitimate; URL features `1` = phishing, `0` = legitimate; malicious URLs `benign / phishing / defacement / malware`.

**Licenses:** the URL features dataset states CC BY 4.0 in its README. The licenses of the other two datasets are not verified. Check their Kaggle pages before redistributing the sample files.

### Data notes

- **URL features:** the dataset has a raw `url` column. Lexical features are re-computed from the URL by `model.EXTRACTORS` and compared with the dataset's own values; only features with at least 98% agreement are used. DNS and WHOIS features need live lookups and are excluded.
- **Malicious URLs, leakage fixed:** the URL scheme (`http(s)://`) almost decides the class in the original data, so the scheme and a leading `www.` are removed before modelling.
- **Email:** the dataset mixes several source corpora, so writing style can reveal the label and scores are likely optimistic.

## Results

Test-set results from a development run on the sample files above (stratified 80/20 split). Re-read final numbers from the Admin Dashboard after training on your machine.

| Engine | Selected model | Accuracy | Macro-F1 |
|---|---|---|---|
| Email | Linear SVM (calibrated) | 0.990 | 0.990 |
| URL features | Random Forest | 0.940 | 0.937 |
| Malicious URL | Linear SVM (calibrated) | 0.927 | 0.902 |

The malicious URL engine finds phishing URLs less reliably (recall about 71%) and can flag short, clean URLs as phishing.

## Deploying on Streamlit Community Cloud

1. Push the project to GitHub. Commit the trained `models/*.pkl` files (about 40 MB in total) and remove `models/*.pkl` from `.gitignore`, because training on the free tier can be slow or run out of memory.
2. Pin the same `scikit-learn` version in `requirements.txt` that you used for training, so the saved models load correctly.
3. On [share.streamlit.io](https://share.streamlit.io) create a new app from the repository with `app.py` as the main file.
4. In the app's **Settings > Secrets** add `GEMINI_API_KEY`, `ADMIN_PASSWORD` and `ADMIN_NAME`.
5. Scan history in SQLite lives on the app's temporary disk and can reset when the app restarts. For permanent history use an external database.

## Limitations

- Models reflect their historical datasets and will miss new attack styles.
- Model confidence is not the probability that an input is malicious or safe.
- "Suspicious" (email) is an uncertainty band on the phishing probability, not a trained class.
- No live reputation lookups, no attachment scanning.
