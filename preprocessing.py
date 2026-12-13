import re
import nltk
nltk.download("stopwords", quiet=True)
from nltk.corpus import stopwords

# we keep negations, otherwise "didnt feel happy" turns into "feel happy"
NEGATIONS = {"not", "no", "nor", "never", "t", "don", "didn", "doesn", "isn", "wasn",
             "aren", "weren", "couldn", "wouldn", "shouldn", "haven", "hasn", "hadn", "won", "ain"}
STOP = set(stopwords.words("english")) - NEGATIONS


def clean(text, remove_stop=True):
    text = text.lower()
    text = re.sub(r"http\S+|\[url\]|@\w+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)   # punctuation, numbers, special chars
    toks = text.split()
    if remove_stop:
        toks = [t for t in toks if t not in STOP]
    return toks
