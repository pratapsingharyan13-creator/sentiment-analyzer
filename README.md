# 🐦 Tweet Sentiment Analyzer

A self-contained **NLP classification** app: type any text and get it classified
as positive, neutral, or negative, powered by a TF-IDF + Logistic Regression
model trained on 14,000+ real, human-labeled airline tweets (bundled with the
project — no external data calls needed at runtime).

## What's inside
```
sentiment-analyzer/
├── app.py               # Streamlit app (UI + training + prediction + explainability)
├── generate_data.py      # Script used to clean the raw tweet data
├── data/tweets.csv        # Bundled, cleaned dataset (~14,000 tweets)
├── requirements.txt       # Python dependencies
└── README.md
```

## Run it locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
Then open the URL it prints (usually http://localhost:8501).

## Deploy on Streamlit Community Cloud (free)
1. Create a new GitHub repo and push this folder's contents to it
   (make sure `data/tweets.csv` is committed too).
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click **Create app** → **Deploy a public app from GitHub**, pick your
   repo/branch, and set the main file to `app.py`.
4. Click **Deploy** — Streamlit Cloud installs `requirements.txt` automatically
   and gives you a public URL in about a minute.

No API keys, secrets, or external services are required — everything the app
needs is in this folder.

## How it works
- **Data**: [Twitter US Airline Sentiment](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment)
  — 14,640 real tweets about US airlines from February 2015, human-labeled as
  positive, neutral, or negative. `generate_data.py` shows the cleaning steps
  (URL/@mention stripping, low-confidence label filtering, deduplication).
- **Model**: `TfidfVectorizer` (unigrams + bigrams) → `LogisticRegression`
  with `class_weight="balanced"` to handle the real class imbalance in the
  data (tweets skew heavily negative).
- **Explainability**: predictions show the specific words that pushed the
  model toward that class, using the model's own learned coefficients.
- **UI**: sidebar text box drives a live prediction; separate tabs cover data
  exploration and model performance (accuracy, macro F1, confusion matrix,
  per-class precision/recall).

## Why this is a strong resume/CV project
- Shows **NLP / unstructured text** skills — distinct from tabular ML work.
- Handles real messiness: **class imbalance**, noisy labels, informal text.
- Has genuine **model interpretability**, a common interview topic.
- Fully deployed — you get a live link to share, not just a notebook.

## Ideas to extend this further
- Swap TF-IDF for **word embeddings** or a **transformer** (e.g. DistilBERT)
  and compare accuracy/F1 — a great "before vs after" story for a report.
- Use the dataset's `negativereason` column for **aspect-based sentiment**
  (e.g. classify *why* a tweet is negative: delays, service, baggage).
- Try **resampling techniques** (e.g. SMOTE) instead of `class_weight` and
  compare results.
- Wrap the trained model as a **REST API** (e.g. with FastAPI) as a second
  deployment target alongside this Streamlit UI.

## Adapting this to your own dataset
1. Replace `data/tweets.csv` with your own labeled text dataset.
2. Update the column names referenced in `app.py` (`clean_text`,
   `airline_sentiment`) to match your data, and adjust `SENTIMENT_COLORS` /
   `SENTIMENT_EMOJI` if your labels differ.
3. Redeploy — no other changes required.

## Tech stack
Streamlit · pandas · scikit-learn · matplotlib
