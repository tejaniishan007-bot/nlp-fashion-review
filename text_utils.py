import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

for resource in ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"]:
    try:
        nltk.download(resource, quiet=True)
    except Exception:
        pass

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"\\b([a-z]+)n't\\b", r"\1 not", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    stop_words = set(stopwords.words("english")) - {"not", "no", "nor"}
    tokens = word_tokenize(text)
    lemma = WordNetLemmatizer()
    tokens = [lemma.lemmatize(w) for w in tokens if w not in stop_words and len(w) > 1]
    return " ".join(tokens)
