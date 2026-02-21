import os
import pandas as pd
from flask import Flask, render_template, request
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

app = Flask(__name__)

# ---------- Train model on startup ----------

# DATA_PATH = os.path.join(os.path.dirname(__file__), "Book.xlsx")

# df = pd.read_excel(DATA_PATH, names=["label", "text"])
# df["label_num"] = df["label"].map({"ham": 0, "spam": 1})

# X_train, X_test, y_train, y_test = train_test_split(
#     df["text"],
#     df["label_num"],
#     test_size=0.2,
#     random_state=42,
#     stratify=df["label_num"],
# )

# vectorizer = TfidfVectorizer(stop_words="english", lowercase=True)
# X_train_tfidf = vectorizer.fit_transform(X_train)

# model = LogisticRegression(max_iter=1000)
# model.fit(X_train_tfidf, y_train)

import joblib

# Load the model from the file
# 'model' will now be a usable machine learning model object
with open("model.joblib", "rb") as file:
    model = joblib.load(file)
with open("tfidf.joblib", "rb") as file:
    vectorizer = joblib.load(file)
def predict_message(msg: str):
    X_vec = vectorizer.transform([msg])
    pred = model.predict(X_vec)[0]
    proba = model.predict_proba(X_vec)[0][pred]
    label = "Spam" if pred == 1 else "Ham"
    return label, float(proba)


# ---------- Routes ----------

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    confidence = None
    text = ""

    if request.method == "POST":
        text = request.form.get("message", "")
        if text.strip():
            label, proba = predict_message(text)
            prediction = label
            confidence = round(proba * 100, 2)

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        text=text,
    )


if __name__ == "__main__":
    # Local dev only; Render will use gunicorn
    app.run(debug=True)
