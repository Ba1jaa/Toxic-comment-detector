import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
from utils import clean_text
from sklearn.model_selection import train_test_split



df = pd.read_csv("data/small_comments.csv")
df['clean'] = df['text'].apply(clean_text)

# Use 20% as test set
test_df = train_test_split(df, test_size=0.2, random_state=42)


# Evaluation functions

def eval_sklearn(model, tfidf, test_df):
    X = tfidf.transform(test_df['clean'])
    y = test_df['toxic']
    pred = model.predict(X)
    try:
        proba = model.predict_proba(X)[:,1]
    except:
        proba = None
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, proba) if proba is not None else None
    }

def eval_transformer(model_dir, test_df):
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    texts = list(test_df['clean'].astype(str).values)
    labels = test_df['toxic'].values
    batch_size = 32
    preds = []
    probs = []
    model.eval()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        enc = tokenizer(batch, truncation=True, padding=True, return_tensors='pt', max_length=128).to(device)
        with torch.no_grad():
            out = model(**enc)
            logits = out.logits.cpu().numpy()
            prob = np.exp(logits) / np.sum(np.exp(logits), axis=1, keepdims=True)
            preds.extend(np.argmax(logits, axis=1).tolist())
            probs.extend(prob[:,1].tolist())
    return {
        "accuracy": accuracy_score(labels, preds),
        "precision": precision_score(labels, preds, zero_division=0),
        "recall": recall_score(labels, preds, zero_division=0),
        "f1": f1_score(labels, preds, zero_division=0),
        "roc_auc": roc_auc_score(labels, probs) if len(set(labels))>1 else None
    }


# Load models and evaluate
tfidf = joblib.load("models/tfidf.joblib")
lr = joblib.load("models/logreg.joblib")
try:
    rf = joblib.load("models/rf.joblib")
except:
    rf = None

print("Evaluating Logistic Regression")
print(eval_sklearn(lr, tfidf, test_df))

if rf:
    print("Evaluating Random Forest")
    print(eval_sklearn(rf, tfidf, test_df))

print("Evaluating Transformer")
print(eval_transformer("models/transformer", test_df))
