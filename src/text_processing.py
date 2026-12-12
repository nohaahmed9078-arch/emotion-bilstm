from collections import Counter
import numpy as np
from preprocessing import clean


def build_vocab(token_lists):
    c = Counter(t for toks in token_lists for t in toks)
    return {w: i + 1 for i, (w, _) in enumerate(c.most_common())}   # 0 is for padding


def to_seq(toks, word_index):
    return [word_index[t] for t in toks if t in word_index]


def pad_pre(seqs, maxlen):
    X = np.zeros((len(seqs), maxlen), dtype="int32")
    for i, s in enumerate(seqs):
        s = s[:maxlen]
        if len(s):
            X[i, -len(s):] = s
    return X


def make_sequences(splits, remove_stop=True):
    tok = {k: [clean(t, remove_stop) for t in df.text] for k, df in splits.items()}
    word_index = build_vocab(tok["train"])        # vocab from train only
    max_len = max(len(t) for t in tok["train"])
    X = {k: pad_pre([to_seq(t, word_index) for t in v], max_len) for k, v in tok.items()}
    y = {k: splits[k]["label"].values for k in splits}
    return X, y, word_index, max_len
