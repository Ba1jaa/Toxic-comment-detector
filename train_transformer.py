import pandas as pd
import numpy as np
import os
from utils import clean_text

import keras
from keras import layers
from keras.preprocessing.text import Tokenizer
from keras.utils import pad_sequences
from sklearn.model_selection import train_test_split
df = pd.read_csv("data/processed/train.csv")

# Use smaller sample for faster training (same as your original approach)
sample_size = min(5000, len(df))
df = df.sample(sample_size, random_state=42)

# Apply your cleaning
df['clean'] = df['text'].apply(clean_text)

# Label column must be integers
df = df.rename(columns={'toxic': 'labels'})
maxlen = 200
vocab_size = 20000

tokenizer = Tokenizer(num_words=vocab_size, oov_token="[UNK]")
tokenizer.fit_on_texts(df['clean'])

# Convert text → integer tokens
X = tokenizer.texts_to_sequences(df['clean'])
X = pad_sequences(X, maxlen=maxlen, padding='post', truncating='post')

y = df['labels'].astype(int).values
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)
from keras import ops

class TransformerBlock(layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, rate=0.1):
        super().__init__()
        self.att = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)
        self.ffn = keras.Sequential([
            layers.Dense(ff_dim, activation="relu"),
            layers.Dense(embed_dim),
        ])
        self.layernorm1 = layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = layers.LayerNormalization(epsilon=1e-6)
        self.dropout1 = layers.Dropout(rate)
        self.dropout2 = layers.Dropout(rate)

    def call(self, inputs):
        attn_output = self.att(inputs, inputs)
        attn_output = self.dropout1(attn_output)
        out1 = self.layernorm1(inputs + attn_output)
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output)
        return self.layernorm2(out1 + ffn_output)


class TokenAndPositionEmbedding(layers.Layer):
    def __init__(self, maxlen, vocab_size, embed_dim):
        super().__init__()
        self.token_emb = layers.Embedding(input_dim=vocab_size, output_dim=embed_dim)
        self.pos_emb = layers.Embedding(input_dim=maxlen, output_dim=embed_dim)

    def call(self, x):
        maxlen_tensor = ops.shape(x)[-1]
        positions = ops.arange(start=0, stop=maxlen_tensor, step=1)
        positions = self.pos_emb(positions)
        x = self.token_emb(x)
        return x + positions
embed_dim = 32
num_heads = 2
ff_dim = 32

inputs = layers.Input(shape=(maxlen,))
embedding_layer = TokenAndPositionEmbedding(maxlen, vocab_size, embed_dim)
x = embedding_layer(inputs)

transformer_block = TransformerBlock(embed_dim, num_heads, ff_dim)
x = transformer_block(x)

x = layers.GlobalAveragePooling1D()(x)
x = layers.Dropout(0.1)(x)
x = layers.Dense(20, activation="relu")(x)
x = layers.Dropout(0.1)(x)
outputs = layers.Dense(2, activation="softmax")(x)

model = keras.Model(inputs=inputs, outputs=outputs)
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)
history = model.fit(
    X_train, y_train,
    epochs=3,
    batch_size=32,
    validation_data=(X_val, y_val)
)
loss, acc = model.evaluate(X_test, y_test)
print("Test accuracy:", acc)
os.makedirs("models/transformer_keras", exist_ok=True)

model.save("models/transformer_keras/model.h5")

# Save tokenizer
import pickle
with open("models/transformer_keras/tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)

print("Keras Transformer saved.")
