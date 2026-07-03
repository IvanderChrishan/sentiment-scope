import re
import nltk
from nltk.corpus import stopwords
from textblob import TextBlob
from transformers import pipeline
import streamlit as st

# Download stopwords sekali
nltk.download('stopwords', quiet=True)

# Cache HuggingFace pipeline supaya tidak load ulang
@st.cache_resource
def load_emotion_model():
    return pipeline(
        "text-classification",
        model="cardiffnlp/twitter-roberta-base-emotion",
        top_k=None
    )

emotion_classifier = load_emotion_model()

def preprocess_text(text: str) -> str:
    """
    Preprocess text untuk analisis sentimen:
    - Lowercase
    - Hapus karakter non-huruf
    - Hapus stopwords bahasa Inggris
    """
    text = re.sub(r'[^a-zA-Z\s]', '', text.lower())
    stop_words = set(stopwords.words('english'))
    text = ' '.join([word for word in text.split() if word not in stop_words])
    return text

def analyze_sentiment(text: str):
    """
    Analisis sentimen menggunakan TextBlob.
    Return label (Positif/Negatif/Netral) dan skor polarity.
    """
    blob = TextBlob(text)
    polarity = blob.sentiment.polarity
    if polarity > 0.1:
        return "Positif", polarity
    elif polarity < -0.1:
        return "Negatif", polarity
    else:
        return "Netral", polarity

def analyze_emotion(text: str):
    """
    Analisis emosi menggunakan HuggingFace model.
    Return label emosi dengan skor tertinggi.
    """
    result = emotion_classifier(text)[0]  # list of dict
    top_emotion = max(result, key=lambda x: x['score'])
    return top_emotion['label'], round(top_emotion['score'], 3)
