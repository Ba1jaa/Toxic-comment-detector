
import pandas as pd
from sklearn.model_selection import train_test_split
from utils import tokenize_and_lemmatize
import os

DATA_PATH = "data/small_comments.csv"
OUT = "data/processed"
os.makedirs(OUT, exist_ok=True)

df = pd.read_csv(DATA_PATH).dropna()
df['clean'] = df['text'].apply(tokenize_and_lemmatize)

train, test = train_test_split(df, test_size=0.2, stratify=df['toxic'])
train, val  = train_test_split(train, test_size=0.2, stratify=train['toxic'])

train.to_csv(f"{OUT}/train.csv", index=False)
val.to_csv(f"{OUT}/val.csv", index=False)
test.to_csv(f"{OUT}/test.csv", index=False)

print("Split sizes:", len(train), len(val), len(test))
