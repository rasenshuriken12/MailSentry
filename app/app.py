import streamlit as st
import joblib
import numpy as np
import os

MODEL_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')

tfidf = joblib.load(os.path.join(MODEL_DIR, 'tfidf_vectorizer.pkl'))
model = joblib.load(os.path.join(MODEL_DIR, 'spam_model.pkl'))
meta = joblib.load(os.path.join(MODEL_DIR, 'model_metadata.pkl'))

st.title("Email Spam Classifier")
st.caption(f"Model: {meta['model_name']} | Threshold: {meta['threshold']}")

text = st.text_area("Paste email text here", height=200)

if st.button("Classify"):
    if not text.strip():
        st.warning("Please paste some email text.")
    else:
        vec = tfidf.transform([text])
        if hasattr(model, 'predict_proba'):
            prob = model.predict_proba(vec)[0][1]
        else:
            score = model.decision_function(vec)[0]
            prob = float(1 / (1 + np.exp(-score)))
        label = "SPAM" if prob >= meta['threshold'] else "HAM"
        st.subheader(f"Prediction: {label}")
        st.progress(float(prob))
        st.write(f"Spam probability: **{prob:.4f}**")
