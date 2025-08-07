import os
import streamlit as st
import praw
import pandas as pd
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from nltk import download
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from dotenv import load_dotenv
from datetime import datetime
import time

# Load environment variables

download("vader_lexicon")

# Initialize sentiment analyzer
analyzer = SentimentIntensityAnalyzer()

# Initialize Reddit client
# Use Streamlit secrets for environment variables
reddit = praw.Reddit(
    client_id=st.secrets["REDDIT_CLIENT_ID"],
    client_secret=st.secrets["REDDIT_CLIENT_SECRET"],
    username=st.secrets["REDDIT_USERNAME"],
    password=st.secrets["REDDIT_PASSWORD"],
    user_agent=st.secrets["REDDIT_USER_AGENT"]
)


# Streamlit UI
st.set_page_config(page_title="LeapPulse", layout="wide")
st.title("LeapLens: Tracking Public Sentiment for LeapScholar")

# Input for brand comparison
brand_input = st.text_input("🔍 Enter brand names to compare (comma-separated):", "leapscholar,upgrad,scaler")
brands = [b.strip() for b in brand_input.split(",") if b.strip()]

@st.cache_data(show_spinner=False)
def fetch_reddit_posts(keyword, limit=100):
    subreddit = reddit.subreddit("all")
    posts = []
    for post in subreddit.search(keyword, limit=limit):
        posts.append({
            "text": post.title + " " + post.selftext,
            "created_utc": datetime.utcfromtimestamp(post.created_utc)
        })
    return posts

def get_sentiment_label(text):
    score = analyzer.polarity_scores(text)["compound"]
    if score >= 0.05:
        return "Positive"
    elif score <= -0.05:
        return "Negative"
    else:
        return "Neutral"

def plot_wordcloud(text_list):
    wc = WordCloud(width=800, height=400, background_color="white").generate(" ".join(text_list))
    fig, ax = plt.subplots()
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    st.pyplot(fig)

# Main logic
comparison_data = []
sentiment_trend_data = []

with st.spinner("🚀 Fetching and analyzing data..."):
    for brand in brands:
        posts = fetch_reddit_posts(brand)
        if not posts:
            continue

        for post in posts:
            post["brand"] = brand
            post["sentiment"] = get_sentiment_label(post["text"])

        df = pd.DataFrame(posts)
        sentiment_counts = df["sentiment"].value_counts().to_dict()
        sentiment_score = sentiment_counts.get("Positive", 0) - sentiment_counts.get("Negative", 0)

        comparison_data.append({
            "Brand": brand,
            "Positive": sentiment_counts.get("Positive", 0),
            "Negative": sentiment_counts.get("Negative", 0),
            "Neutral": sentiment_counts.get("Neutral", 0),
            "Total": len(posts),
            "Sentiment Score": sentiment_score
        })

        sentiment_trend_data.append(df)

# Display results
if comparison_data:
    df_comp = pd.DataFrame(comparison_data)
    df_trend = pd.concat(sentiment_trend_data)

    st.subheader("📊 Sentiment Distribution by Brand")
    st.dataframe(df_comp[["Brand", "Positive", "Neutral", "Negative", "Sentiment Score", "Total"]])
    st.bar_chart(df_comp.set_index("Brand")[["Positive", "Negative", "Neutral"]])

    st.subheader("📈 Sentiment Trend Over Time")
    trend_chart_data = (
        df_trend.groupby([df_trend["created_utc"].dt.date, "brand", "sentiment"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )
    selected_brand = st.selectbox("Select brand for sentiment trend", brands)

    brand_trend = trend_chart_data[trend_chart_data["brand"] == selected_brand]
    st.line_chart(brand_trend.set_index("created_utc")[["Positive", "Negative", "Neutral"]])

    st.subheader("🏆 Competitor Ranking (by Sentiment Score)")
    ranked_df = df_comp.sort_values(by="Sentiment Score", ascending=False)
    st.dataframe(ranked_df[["Brand", "Sentiment Score", "Positive", "Negative"]])

    st.subheader("📤 Download Sentiment Report")
    csv = df_comp.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download CSV Report",
        data=csv,
        file_name="brand_sentiment_report.csv",
        mime="text/csv"
    )

    st.subheader(f"☁️ Word Cloud – {selected_brand.capitalize()}")
    selected_posts = df_trend[df_trend["brand"] == selected_brand]["text"].tolist()
    plot_wordcloud(selected_posts)

    st.subheader("🔥 Top Positive Mentions")
    for t in df_trend[(df_trend["brand"] == selected_brand) & (df_trend["sentiment"] == "Positive")].head(3)["text"]:
        st.success(t)

    st.subheader("⚠️ Top Negative Mentions")
    for t in df_trend[(df_trend["brand"] == selected_brand) & (df_trend["sentiment"] == "Negative")].head(3)["text"]:
        st.error(t)
else:
    st.warning("No data found for the entered brand(s). Try different names.")

