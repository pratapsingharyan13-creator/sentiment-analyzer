"""
Cleans the raw Twitter US Airline Sentiment dataset into data/tweets.csv,
used by the app. Run once to regenerate; the processed file is already
bundled with the project.
"""

import re
import pandas as pd

df = pd.read_csv("data/tweets_raw.csv")

KEEP_COLS = ["airline_sentiment", "airline_sentiment_confidence",
             "airline", "negativereason", "retweet_count", "text", "tweet_created"]
df = df[KEEP_COLS].copy()

# Drop rows with missing text/label, and low-confidence labels (noisy annotations)
df = df.dropna(subset=["text", "airline_sentiment"])
df = df[df["airline_sentiment_confidence"] >= 0.5].copy()


def clean_text(text):
    text = str(text)
    text = re.sub(r"http\S+|www\.\S+", "", text)      # URLs
    text = re.sub(r"@\w+", "", text)                   # @mentions
    text = re.sub(r"#(\w+)", r"\1", text)               # keep hashtag word, drop '#'
    text = re.sub(r"\s+", " ", text).strip()
    return text


df["clean_text"] = df["text"].apply(clean_text)
df = df[df["clean_text"].str.len() >= 3]  # drop near-empty tweets after cleaning
df["text_length"] = df["clean_text"].str.split().apply(len)

df = df.drop_duplicates(subset=["clean_text"]).reset_index(drop=True)

df.to_csv("data/tweets.csv", index=False)
print(f"Kept {len(df)} tweets (of {len(pd.read_csv('data/tweets_raw.csv'))} raw rows)")
print(df["airline_sentiment"].value_counts())
