"""
Basic Machine Learning Example:
Text Classification using Logistic Regression
"""

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report


def main():
    # --- Step 1: Load dataset ---
    categories = ["rec.sport.hockey", "sci.space", "comp.graphics", "talk.politics.mideast"]
    newsgroups = fetch_20newsgroups(
        subset="train", categories=categories, remove=("headers", "footers", "quotes")
    )

    print(f"Number of samples: {len(newsgroups.data)}")
    print("Categories:", newsgroups.target_names)
    print("\nExample text:\n", newsgroups.data[0][:300], "...")

    # --- Step 2: Preprocess text into features ---
    vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
    X = vectorizer.fit_transform(newsgroups.data)
    y = newsgroups.target

    print("Shape of feature matrix:", X.shape)

    # --- Step 3: Train Logistic Regression model ---
    model = LogisticRegression(max_iter=200)
    model.fit(X, y)

    # --- Step 4: Evaluate ---
    y_pred = model.predict(X)
    accuracy = accuracy_score(y, y_pred)
    print(f"\nModel Accuracy: {accuracy:.4f}\n")
    print("Classification Report:\n", classification_report(y, y_pred, target_names=newsgroups.target_names))


if __name__ == "__main__":
    main()
