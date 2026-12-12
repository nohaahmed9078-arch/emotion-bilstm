import os, subprocess
import numpy as np
from preprocessing import clean
from config import VEC_URL, VEC_PATH, EMB_DIM


def download_fasttext():
    if not os.path.isfile(VEC_PATH):
        subprocess.run(["wget", "-q", "-nc", VEC_URL], check=True)
        subprocess.run(["unzip", "-q", "-n", "wiki-news-300d-1M-subword.vec.zip"], check=True)


def load_fasttext(splits, path=VEC_PATH):
    # the file has 1M words, we only keep the ones that appear in our tweets
    needed = set(t for df in splits.values() for text in df.text for t in clean(text, False))
    vecs = {}
    with open(path, encoding="utf-8", newline="\n", errors="ignore") as f:
        next(f)
        for line in f:
            word, rest = line.split(" ", 1)
            if word in needed and word not in vecs:
                vecs[word] = np.asarray(rest.split(), dtype="float32")
    return vecs


def build_embedding_matrix(word_index, ft_vecs, emb_dim=EMB_DIM):
    emb = np.zeros((len(word_index) + 1, emb_dim), dtype="float32")   # unknown words stay zero
    hit = 0
    for w, i in word_index.items():
        v = ft_vecs.get(w)
        if v is not None:
            emb[i] = v
            hit += 1
    print(f"embedding coverage: {hit / len(word_index):.1%}")
    return emb
