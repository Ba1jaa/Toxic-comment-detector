from utils import clean_text, tokenize_and_lemmatize

def test_clean_text():
    assert clean_text("HELLO!!!") == "hello"
    print("clean_text OK")

def test_tokenize_and_lemmatize():
    assert isinstance(tokenize_and_lemmatize("Cats running"), str)
    print("tokenize_and_lemmatize OK")

if __name__ == "__main__":
    test_clean_text()
    test_tokenize_and_lemmatize()
