"""
Tweet Sentiment Analyzer
--------------------------
A self-contained NLP classification app built with Streamlit.
Trains a TF-IDF + Logistic Regression model on the Twitter US Airline
Sentiment dataset (14k+ real tweets) and classifies any text you type as
positive, neutral, or negative — with word-level explainability.
"""

import re
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

# --------------------------------------------------------------------------
# Page config
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="Tweet Sentiment Analyzer",
    page_icon="🐦",
    layout="wide",
)

SENTIMENT_COLORS = {"negative": "#e07a5f", "neutral": "#f2cc8f", "positive": "#81b29a"}
SENTIMENT_EMOJI = {"negative": "😠", "neutral": "😐", "positive": "🙂"}

EXAMPLES = {
    "Pick an example…": "",
    "Positive example": "Just landed and my bag was the first one off the belt. Great flight, comfy seats, friendly crew!",
    "Negative example": "3 hour delay, no updates from staff, and my connecting flight left without me. Never flying this airline again.",
    "Neutral example": "Flight from Chicago to Denver, landed on time. Nothing special to report either way.",
}


def clean_text(text):
    text = str(text)
    text = re.sub(r"http\S+|www\.\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#(\w+)", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# --------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------
@st.cache_data
def load_data():
    return pd.read_csv("data/tweets.csv")


# --------------------------------------------------------------------------
# Model training (cached so it only runs once per app session)
# --------------------------------------------------------------------------
@st.cache_resource
def train_model():
    df = load_data()
    X = df["clean_text"]
    y = df["airline_sentiment"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = Pipeline(steps=[
        ("tfidf", TfidfVectorizer(max_features=6000, ngram_range=(1, 2),
                                   stop_words="english", min_df=2)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ])
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1_macro": f1_score(y_test, y_pred, average="macro"),
        "report": classification_report(y_test, y_pred, output_dict=True),
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=pipeline.classes_),
        "labels": pipeline.classes_,
    }
    return pipeline, metrics


def explain_prediction(text, pipeline, top_n=8):
    """Return the words in `text` that pushed the prediction toward its class."""
    vectorizer = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]

    vec = vectorizer.transform([text])
    pred_idx = list(clf.classes_).index(pipeline.predict([text])[0])
    coefs = clf.coef_[pred_idx]

    contributions = vec.multiply(coefs).toarray().flatten()
    feature_names = vectorizer.get_feature_names_out()

    nonzero = np.nonzero(contributions)[0]
    ranked = sorted(nonzero, key=lambda i: contributions[i], reverse=True)[:top_n]
    return [(feature_names[i], contributions[i]) for i in ranked if contributions[i] > 0]


@st.cache_data
def top_words_by_sentiment(_df_unused=None, top_n=12):
    df = load_data()
    results = {}
    for sentiment in ["negative", "neutral", "positive"]:
        texts = df.loc[df["airline_sentiment"] == sentiment, "clean_text"]
        cv = CountVectorizer(stop_words="english", max_features=top_n)
        counts = cv.fit_transform(texts)
        freqs = np.asarray(counts.sum(axis=0)).flatten()
        words = cv.get_feature_names_out()
        results[sentiment] = pd.Series(freqs, index=words).sort_values(ascending=True)
    return results


model, metrics = train_model()
df = load_data()

# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
st.sidebar.header("✍️ Try it yourself")
example_choice = st.sidebar.selectbox("Load an example", list(EXAMPLES.keys()))
default_text = EXAMPLES[example_choice] if example_choice != "Pick an example…" else \
    "The flight was delayed by 2 hours but the crew kept us updated the whole time."
user_text = st.sidebar.text_area("Or write your own text", value=default_text, height=140)

st.sidebar.divider()
st.sidebar.caption(f"Model trained on {len(df):,} real airline tweets.")

# --------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------
st.title("🐦 Tweet Sentiment Analyzer")
st.markdown(
    "An **NLP classification model** (TF-IDF + Logistic Regression) trained on the "
    f"Twitter US Airline Sentiment dataset ({len(df):,} real, human-labeled tweets). "
    "Type any text in the sidebar to classify it as positive, neutral, or negative."
)

tab_predict, tab_explore, tab_model, tab_about = st.tabs(
    ["🔮 Analyze", "📊 Explore Data", "🧠 Model Performance", "ℹ️ About"]
)

# --------------------------------------------------------------------------
# Tab 1 — Analyze
# --------------------------------------------------------------------------
with tab_predict:
    if not user_text.strip():
        st.info("Enter some text in the sidebar to see a prediction.")
    else:
        cleaned = clean_text(user_text)
        proba = model.predict_proba([cleaned])[0]
        pred_label = model.classes_[np.argmax(proba)]

        col1, col2 = st.columns([1.2, 1])

        with col1:
            st.subheader("Prediction")
            st.markdown(f"## {SENTIMENT_EMOJI[pred_label]} **{pred_label.capitalize()}**")

            proba_df = pd.DataFrame({
                "sentiment": model.classes_,
                "probability": proba,
            }).sort_values("probability", ascending=True)

            fig, ax = plt.subplots(figsize=(5, 2.5))
            colors = [SENTIMENT_COLORS[s] for s in proba_df["sentiment"]]
            ax.barh(proba_df["sentiment"], proba_df["probability"], color=colors)
            ax.set_xlim(0, 1)
            ax.set_xlabel("Probability")
            for i, (s, p) in enumerate(zip(proba_df["sentiment"], proba_df["probability"])):
                ax.text(p + 0.02, i, f"{p:.0%}", va="center")
            st.pyplot(fig)

        with col2:
            st.subheader("Why this prediction?")
            top_words = explain_prediction(cleaned, model)
            if top_words:
                st.caption("Words that pushed the model toward this prediction:")
                for word, score in top_words:
                    st.markdown(
                        f"<span style='background-color:{SENTIMENT_COLORS[pred_label]}44; "
                        f"padding:3px 8px; border-radius:6px; margin:2px; display:inline-block'>"
                        f"{word} <b>+{score:.2f}</b></span>",
                        unsafe_allow_html=True,
                    )
            else:
                st.caption("No individual words stood out strongly for this prediction.")

        st.caption(
            "This is a statistical estimate from a linear model trained on airline tweets — "
            "it may not generalize perfectly to very different kinds of text."
        )

# --------------------------------------------------------------------------
# Tab 2 — Explore Data
# --------------------------------------------------------------------------
with tab_explore:
    c1, c2, c3 = st.columns(3)
    c1.metric("Tweets", f"{len(df):,}")
    c2.metric("Airlines covered", df["airline"].nunique())
    c3.metric("Negative share", f"{(df['airline_sentiment'] == 'negative').mean():.0%}")

    st.divider()
    colA, colB = st.columns(2)

    with colA:
        st.markdown("**Sentiment distribution**")
        fig, ax = plt.subplots()
        counts = df["airline_sentiment"].value_counts()
        colors = [SENTIMENT_COLORS[s] for s in counts.index]
        ax.bar(counts.index, counts.values, color=colors)
        ax.set_ylabel("Number of tweets")
        st.pyplot(fig)

    with colB:
        st.markdown("**Sentiment by airline**")
        pivot = pd.crosstab(df["airline"], df["airline_sentiment"], normalize="index")
        pivot = pivot[["negative", "neutral", "positive"]]
        fig, ax = plt.subplots()
        pivot.plot(kind="barh", stacked=True, ax=ax,
                   color=[SENTIMENT_COLORS[c] for c in pivot.columns])
        ax.set_xlabel("Share of tweets")
        ax.set_ylabel("")
        ax.legend(loc="lower right", fontsize=8)
        st.pyplot(fig)

    st.divider()
    st.markdown("**Most common words by sentiment**")
    word_data = top_words_by_sentiment()
    colC, colD, colE = st.columns(3)
    for col, sentiment in zip([colC, colD, colE], ["negative", "neutral", "positive"]):
        with col:
            st.caption(f"{SENTIMENT_EMOJI[sentiment]} {sentiment.capitalize()}")
            fig, ax = plt.subplots(figsize=(4, 4))
            word_data[sentiment].plot(kind="barh", ax=ax, color=SENTIMENT_COLORS[sentiment])
            ax.set_xlabel("Count")
            st.pyplot(fig)

# --------------------------------------------------------------------------
# Tab 3 — Model Performance
# --------------------------------------------------------------------------
with tab_model:
    c1, c2 = st.columns(2)
    c1.metric("Accuracy", f"{metrics['accuracy']:.1%}")
    c2.metric("Macro F1-score", f"{metrics['f1_macro']:.3f}")
    st.caption("Macro F1 weighs all 3 classes equally, which matters here since "
               "the dataset is imbalanced (mostly negative tweets).")

    colA, colB = st.columns(2)

    with colA:
        st.markdown("**Confusion matrix**")
        fig, ax = plt.subplots()
        cm = metrics["confusion_matrix"]
        labels = metrics["labels"]
        ax.imshow(cm, cmap="Blues")
        for (i, j), val in np.ndenumerate(cm):
            ax.text(j, i, str(val), ha="center", va="center", fontsize=11)
        ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=20)
        ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        st.pyplot(fig)

    with colB:
        st.markdown("**Precision / Recall / F1 by class**")
        report_df = pd.DataFrame(metrics["report"]).T
        report_df = report_df.loc[["negative", "neutral", "positive"], ["precision", "recall", "f1-score"]]
        st.dataframe(report_df.style.format("{:.2f}"), width="stretch")

# --------------------------------------------------------------------------
# Tab 4 — About
# --------------------------------------------------------------------------
with tab_about:
    st.markdown(f"""
    ### About this project
    - **Dataset**: [Twitter US Airline Sentiment](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment)
      — {len(df):,} real tweets about US airlines from February 2015, human-labeled as
      positive, neutral, or negative. Bundled as `data/tweets.csv` — no external calls
      needed at runtime.
    - **Preprocessing**: tweets are cleaned (URLs and @mentions stripped, hashtags kept as
      words), and low-confidence labels are filtered out — see `generate_data.py`.
    - **Model**: `TfidfVectorizer` (unigrams + bigrams, 6,000 features) feeding a
      `LogisticRegression` classifier with `class_weight="balanced"` to handle the
      class imbalance (the data skews heavily negative).
    - **Explainability**: for any prediction, the app shows which words contributed most
      to that class using the model's own learned coefficients — a simple but genuine
      form of interpretability worth discussing in an interview.
    - **Stack**: Streamlit + pandas + scikit-learn + matplotlib.

    ### Why this is a strong resume project
    - Demonstrates **NLP / unstructured text** skills, distinct from tabular ML projects.
    - Handles a **real-world data challenge**: class imbalance, noisy labels, short/informal text.
    - Includes basic **model interpretability**, which interviewers often ask about directly.
    - Deployed end-to-end — you can link a live demo, not just a notebook.

    ### Ideas to extend this for a college project or interview talking point
    - Swap TF-IDF + Logistic Regression for **word embeddings** (e.g. GloVe) or a
      **transformer** (e.g. DistilBERT) and compare accuracy/F1.
    - Add **aspect-based sentiment** — classify sentiment toward specific issues
      (delays, service, baggage) using the `negativereason` column already in the data.
    - Try **SMOTE or other resampling** techniques instead of `class_weight="balanced"`
      and compare results.
    - Package the trained model as a **REST API** (e.g. with FastAPI) as a separate
      deployment target beyond this Streamlit UI.

    ### Reuse this template
    1. Replace `data/tweets.csv` with your own labeled text dataset.
    2. Update the column names referenced in `app.py` (`clean_text`, `airline_sentiment`)
       to match your data, and update `SENTIMENT_COLORS`/`SENTIMENT_EMOJI` if your labels differ.
    3. Redeploy — no other changes required.
    """)
