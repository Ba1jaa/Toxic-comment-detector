import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils import resample
import joblib, os

OUT = "models"
os.makedirs(OUT, exist_ok=True)

# Load training data
train = pd.read_csv("data/processed/train.csv")

# Fill NaN in 'clean' column and ensure string type
train['clean'] = train['clean'].fillna("").astype(str)

# oversample toxic comments to balance classes
train_toxic = train[train.toxic==1]
train_non   = train[train.toxic==0]

train_toxic_up = resample(
    train_toxic,
    replace=True,
    n_samples=len(train_non),
    random_state=42
)
train_balanced = pd.concat([train_non, train_toxic_up])

# -----------------------------
# TF-IDF vectorizer
# -----------------------------
tfidf = TfidfVectorizer(max_features=10000, ngram_range=(1,3), min_df=2, max_df=0.9)
X_train = tfidf.fit_transform(train_balanced['clean'])
y_train = train_balanced['toxic']

# -----------------------------
# Logistic Regression
# -----------------------------
lr = LogisticRegression(
    max_iter=500,
    class_weight='balanced',
    solver='liblinear',
    random_state=42
)
lr.fit(X_train, y_train)

# -----------------------------
# Random Forest
# -----------------------------
rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=20,
    class_weight='balanced',
    n_jobs=-1,
    random_state=42
)
rf.fit(X_train, y_train)

# -----------------------------
# Save models
# -----------------------------
joblib.dump(tfidf, f"{OUT}/tfidf.joblib")
joblib.dump(lr, f"{OUT}/logreg.joblib")
joblib.dump(rf, f"{OUT}/rf.joblib")
print("Classical models saved successfully.")
