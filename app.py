from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np
import re
import string
import nltk

# Download stopwords (first time only)
nltk.download('stopwords')
from nltk.corpus import stopwords

# -------------------- Flask App Setup --------------------
app = Flask(__name__)
CORS(app)  
# -------------------- Load Model & Vectorizer --------------------
try:
    model = joblib.load("fake_news_model.pkl")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")
except Exception as e:
    model = None
    vectorizer = None
    print("❌ Error loading model or vectorizer:", e)

# -------------------- Text Cleaning Function --------------------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub(r'\n', '', text)
    text = re.sub(r'\w*\d\w*', '', text)
    text = " ".join(
        word for word in text.split()
        if word not in stopwords.words('english')
    )
    return text

# -------------------- API Route --------------------
@app.route("/predict", methods=["POST"])
def predict():
    if model is None or vectorizer is None:
        return jsonify({
            "error": "Model not loaded"
        }), 500

    data = request.json

    title = data.get("title", "").strip()
    article = data.get("article", "").strip()

    if not title and not article:
        return jsonify({
            "error": "Please provide title or article content"
        }), 400

    full_text = title + " " + article
    cleaned_text = clean_text(full_text)

    if len(cleaned_text.split()) < 3:
        return jsonify({
            "error": "Input text is too short"
        }), 400

    vect_text = vectorizer.transform([cleaned_text])

    if vect_text.nnz == 0:
        return jsonify({
            "error": "Text does not contain meaningful words"
        }), 400

    prediction = model.predict(vect_text)[0]
    prob = model.predict_proba(vect_text)[0]

    label = "REAL" if prediction == 1 else "FAKE"
    confidence = round(np.max(prob) * 100, 2)

    return jsonify({
        "label": label,
        "confidence": confidence,
        "message": f"The news is predicted as {label}"
    })

# -------------------- Run App --------------------
if __name__ == "__main__":
    app.run(debug=True)
