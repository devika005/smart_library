import pandas as pd
import numpy as np
import pickle
import os

# Load dataset
df = pd.read_csv(os.path.join("..", "data", "good_books_dataset.csv"))

# Create Trend Score
df["trend_score"] = (df["popularity"] * 0.7) + (df["rating"] * 0.3)

# Learn average trending score per genre
genre_trend = df.groupby("genre")["trend_score"].mean()

# Save the model
with open("trend_model.pkl", "wb") as f:
    pickle.dump(genre_trend, f)

print("✅ Training Complete: trend_model.pkl created successfully!")
