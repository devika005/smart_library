import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
dataset_path = os.path.join(BASE, "data", "good_books_dataset.csv")

df = pd.read_csv(dataset_path)

# Use book titles for semantic similarity
titles = df['title'].values

vectorizer = TfidfVectorizer(stop_words='english')
tfidf_matrix = vectorizer.fit_transform(titles)

# Compute similarity between every pair of books
similarity_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)

# Save everything
model_path = os.path.join(BASE, "model", "similarity_model.pkl")

with open(model_path, "wb") as f:
    pickle.dump((df, similarity_matrix), f)

print("✅ Similarity model trained and saved as similarity_model.pkl")
