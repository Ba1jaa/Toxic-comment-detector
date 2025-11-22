import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset
import os
from utils import clean_text

df = pd.read_csv("data/processed/train.csv")
sample_size = min(5000, len(df))  # FIXED
df = df.sample(sample_size, random_state=42)
df['clean'] = df['text'].apply(clean_text)
df = df.rename(columns={'toxic':'labels'})

ds = Dataset.from_pandas(df[['clean','labels']].rename(columns={'clean':'text'}))

tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)

def preprocess(examples):
    return tokenizer(examples['text'], truncation=True, padding='max_length', max_length=128)

ds = ds.map(preprocess, batched=True).remove_columns(['text'])

os.makedirs("models/transformer", exist_ok=True)


training_args = TrainingArguments(
    output_dir="models/transformer",
    num_train_epochs=3,
    per_device_train_batch_size=16,
    save_strategy="epoch",
    logging_steps=50,
    learning_rate=5e-5,
    weight_decay=0.01,
    report_to="none"
)


trainer = Trainer(model=model, args=training_args, train_dataset=ds)
trainer.train()

model.save_pretrained("models/transformer")
tokenizer.save_pretrained("models/transformer")
print("Transformer saved.")
