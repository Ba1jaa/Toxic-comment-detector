import streamlit as st
import joblib
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
from utils import tokenize_and_lemmatize

st.title("Comment Classifier Demo")

model_choice = st.selectbox("Model", ["LogisticRegression", "RandomForest", "Transformer"])
text = st.text_area("Enter a comment", value="I hate you!")

if st.button("Predict"):
    cleaned = tokenize_and_lemmatize(text)
    if model_choice in ["LogisticRegression", "RandomForest"]:
        tfidf = joblib.load("models/tfidf.joblib")
        model = joblib.load(f"models/{'logreg' if model_choice=='LogisticRegression' else 'rf'}.joblib")
        vect = tfidf.transform([cleaned])
        pred = model.predict(vect)[0]
        try:
            proba = model.predict_proba(vect)[0][1]
        except:
            proba = None
        st.write("Prediction:", "TOXIC" if pred==1 else "NOT TOXIC")
        if proba is not None:
            st.write(f"Confidence (prob for toxic): {proba:.3f}")
    else:
        tokenizer = AutoTokenizer.from_pretrained("models/transformer")
        model = AutoModelForSequenceClassification.from_pretrained("models/transformer")
        device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
        model.to(device)
        enc = tokenizer(cleaned, truncation=True, padding=True, return_tensors='pt').to(device)
        with torch.no_grad():
            out = model(**enc)
            logits = out.logits.cpu().numpy()
            prob = torch.softmax(torch.tensor(logits), dim=1).numpy()
            pred = int(logits.argmax(axis=1)[0])
            st.write("Prediction:", "TOXIC" if pred==1 else "NOT TOXIC")
            st.write(f"Confidence (prob for toxic): {prob[0,1]:.3f}")
