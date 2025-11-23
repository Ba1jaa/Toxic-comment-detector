# Comment Classifier Project

## Overview

This project is a **comment toxicity classification** system. It loads data from the Civil Comments dataset, preprocesses it, trains multiple machine learning models, and provides a **Streamlit web app** to test predictions.

---

##  Project Structure

```
project/
│── data_load.py          # Load dataset (fast version with progress bar)
│── preprocess.py         # Clean and preprocess data
│── utils.py              # Helper functions (tokenize and lemmatize)
│── train_models.py       # Train classical ML models
│── train_transformer.py  # Train Transformer model
│── evaluate.py           # Test and evaluate models
│── web.py                # Streamlit web app
│── requirements.txt      # Dependencies
│── data/                 # Stored CSV files
```

---

## Installation


 # pip install -r requirements.txt
```


### 1. Load and preprocess data

```bash
python data_load.py
python preprocess.py
```

### 2. Train models

```bash
python train_models.py
python train_transformer.py
```

### 3. Evaluate models

```bash
python evaluate.py
```

### 4. Run Streamlit Web App

```bash
streamlit run web.py
```

---

##  Models Used

* Logistic Regression
* Random Forest
* Transformer (HuggingFace model)

##  Example Prediction
```text
Input: "I hate you!"
Output: Toxic (1)
