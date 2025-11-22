
from datasets import load_dataset
import pandas as pd
import os
from tqdm import tqdm

OUTPUT = "data"
os.makedirs(OUTPUT, exist_ok=True)

def load_small():
    ds = load_dataset("civil_comments", split="train", streaming=True)
    # https://huggingface.co/datasets/civil_comments
    rows = []
    LIMIT = 5000

    # tqdm shows real-time progress while streaming
    for i, row in tqdm(enumerate(ds), total=LIMIT, desc="Downloading & Processing"):
        if i >= LIMIT:
            break
        rows.append({
            "text": row["text"],
            "toxic": int(row["toxicity"] > 0)
        })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUTPUT, "small_comments.csv"), index=False)
    print("Saved sample dataset:", df.shape)
    return df

if __name__ == "__main__":
    load_small()
