import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

STOPWORDS = set(stopwords.words('english'))
LEMMATIZER = WordNetLemmatizer()

def clean_text(text: str) -> str:
    if text is None:
        return ""
    text = re.sub(r"http\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"[^A-Za-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    text = text.strip().lower()
    return text

def tokenize_and_lemmatize(text: str, remove_stopwords=True) -> str:
    t = clean_text(text)
    words = [w for w in t.split() if not (remove_stopwords and w in STOPWORDS)]
    words = [LEMMATIZER.lemmatize(w) for w in words]
    return " ".join(words)
