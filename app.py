from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sentence_transformers import SentenceTransformer
import json
import os

app = Flask(__name__)

# Global variables for the model
pipeline = None
label_map = None
category_map = None


class DescriptionEmbedder(BaseEstimator, TransformerMixin):
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        descriptions = [x[0] for x in X]  # extract descriptions
        embeddings = self.model.encode(descriptions)
        amounts = np.array(
            [[x[1]] for x in X]
        )  # extract amounts and keep shape (n_samples, 1)
        return np.hstack((embeddings, amounts))  # combine embeddings + amounts


def create_dummy_dataset():
    """Create a realistic dummy dataset for transaction categorization"""
    np.random.seed(42)

    # Define categories and their typical transaction patterns
    categories_data = {
        "Groceries": {
            "merchants": [
                "Trader Joe's",
                "Whole Foods",
                "Safeway",
                "Kroger",
                "Walmart",
                "Target",
                "Costco",
                "Publix",
            ],
            "amount_range": (5, 150),
            "count": 200,
        },
        "Restaurants": {
            "merchants": [
                "McDonald's",
                "Starbucks",
                "Chipotle",
                "Subway",
                "Pizza Hut",
                "Domino's",
                "Taco Bell",
                "Burger King",
            ],
            "amount_range": (3, 50),
            "count": 180,
        },
        "Gas": {
            "merchants": [
                "Shell",
                "Exxon",
                "Chevron",
                "BP",
                "Mobil",
                "7-Eleven",
                "Circle K",
                "Speedway",
            ],
            "amount_range": (20, 80),
            "count": 120,
        },
        "Entertainment": {
            "merchants": [
                "Netflix",
                "Spotify",
                "Amazon Prime",
                "Hulu",
                "Disney+",
                "Movie Theater",
                "Concert",
                "Sports Game",
            ],
            "amount_range": (5, 200),
            "count": 150,
        },
        "Shopping": {
            "merchants": [
                "Amazon.com",
                "eBay",
                "Best Buy",
                "Macy's",
                "Nordstrom",
                "Zara",
                "H&M",
                "Nike",
            ],
            "amount_range": (10, 500),
            "count": 160,
        },
        "Healthcare": {
            "merchants": [
                "CVS Pharmacy",
                "Walgreens",
                "Hospital",
                "Doctor Office",
                "Dentist",
                "Pharmacy",
                "Medical Center",
            ],
            "amount_range": (15, 300),
            "count": 100,
        },
        "Transportation": {
            "merchants": [
                "Uber",
                "Lyft",
                "Metro",
                "Bus",
                "Train",
                "Taxi",
                "Parking",
                "Toll",
            ],
            "amount_range": (2, 50),
            "count": 140,
        },
        "Utilities": {
            "merchants": [
                "Electric Company",
                "Water Department",
                "Internet Provider",
                "Phone Company",
                "Gas Company",
            ],
            "amount_range": (30, 200),
            "count": 80,
        },
    }

    transactions = []

    for category, data in categories_data.items():
        for _ in range(data["count"]):
            merchant = np.random.choice(data["merchants"])
            amount = np.random.uniform(data["amount_range"][0], data["amount_range"][1])
            amount = round(amount, 2)

            # Add some variation to merchant names
            if np.random.random() < 0.3:
                merchant += f" #{np.random.randint(1000, 9999)}"

            transactions.append(
                {"Description": merchant, "Amount": amount, "Category": category}
            )

    return pd.DataFrame(transactions)


def train_model():
    """Train the ML model with dummy data"""
    global pipeline, label_map, category_map

    print("Creating dummy dataset...")
    df = create_dummy_dataset()

    print("Preparing data...")
    categories = df["Category"].unique()
    category_map = {category: idx for idx, category in enumerate(categories)}
    label_map = {v: k for k, v in category_map.items()}

    df["Category_label"] = df["Category"].map(category_map)

    # Keep only classes with at least 2 samples
    df = df.groupby("Category_label").filter(lambda x: len(x) > 2)

    X = df[["Description", "Amount"]].values.tolist()
    y = df["Category_label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Training model...")
    pipeline = Pipeline(
        [("embed", DescriptionEmbedder()), ("knn", KNeighborsClassifier(n_neighbors=3))]
    )

    pipeline.fit(X_train, y_train)
    accuracy = pipeline.score(X_test, y_test)

    print(f"Model trained with accuracy: {accuracy:.3f}")
    return accuracy


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        description = data["description"]
        amount = float(data["amount"])

        # Make prediction
        sample = [[description, amount]]
        pred = pipeline.predict(sample)
        category = label_map[pred[0]]

        # Get prediction probabilities
        probabilities = pipeline.predict_proba(sample)[0]
        prob_dict = {label_map[i]: float(prob) for i, prob in enumerate(probabilities)}

        return jsonify(
            {
                "success": True,
                "category": category,
                "probabilities": prob_dict,
                "confidence": float(max(probabilities)),
            }
        )

    except Exception as e:
        return jsonify({"success": False, "error": str(e)})


@app.route("/model_info")
def model_info():
    """Return model information and statistics"""
    if pipeline is None:
        return jsonify({"error": "Model not trained"})

    # Get some sample predictions
    sample_transactions = [
        ["Trader Joe's", 23.17],
        ["Amazon.com", 50.00],
        ["Shell Gas Station", 45.50],
        ["Netflix", 15.99],
        ["Uber", 12.50],
    ]

    predictions = []
    for desc, amount in sample_transactions:
        pred = pipeline.predict([[desc, amount]])[0]
        prob = pipeline.predict_proba([[desc, amount]])[0]
        category = label_map[pred]
        confidence = float(max(prob))

        predictions.append(
            {
                "description": desc,
                "amount": amount,
                "category": category,
                "confidence": confidence,
            }
        )

    return jsonify(
        {"categories": list(label_map.values()), "sample_predictions": predictions}
    )


if __name__ == "__main__":
    print("Training model...")
    train_model()
    print("Starting web application...")
    app.run(debug=True, host="0.0.0.0", port=5000)
