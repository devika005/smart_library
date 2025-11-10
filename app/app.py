import streamlit as st
import pandas as pd
import pickle
import os
from sklearn.metrics.pairwise import cosine_similarity

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

dataset_path = os.path.join(BASE, "data", "good_books_dataset.csv")
trend_model_path = os.path.join(BASE, "model", "trend_model.pkl")
similarity_model_path = os.path.join(BASE, "model", "similarity_model.pkl")

df = pd.read_csv(dataset_path)

with open(trend_model_path, "rb") as f:
    genre_trend = pickle.load(f)

with open(similarity_model_path, "rb") as f:
    df_sim, similarity_matrix = pickle.load(f)

st.title("📚 AI Book Recommendation System")

genres = df["genre"].unique()
selected_genre = st.selectbox("Select Genre", genres)

st.write(f"🔥 Genre Trend Score: **{genre_trend[selected_genre]:.2f}**")

subset = df[df["genre"] == selected_genre].copy()
subset["trend_score"] = (subset["popularity"] * 0.7) + (subset["rating"] * 0.3)
subset = subset.sort_values(by="trend_score", ascending=False)

st.subheader("🔥 Trending Books")
st.dataframe(subset[['title', 'author', 'rating', 'popularity']].reset_index(drop=True))

# --- Similarity Recommendation Section ---
st.subheader("🎯 Find Similar Books")

book_list = df["title"].tolist()
selected_book = st.selectbox("Select a book to find similar recommendations:", book_list)

if st.button("Recommend Similar Books"):
    index = book_list.index(selected_book)
    similarity_scores = list(enumerate(similarity_matrix[index]))
    similar_books = sorted(similarity_scores, key=lambda x: x[1], reverse=True)[1:6]

    st.write("📌 **Books similar to:**", selected_book)
    results = df.iloc[[i[0] for i in similar_books]][['title', 'author', 'genre', 'rating']]
    st.dataframe(results.reset_index(drop=True))
