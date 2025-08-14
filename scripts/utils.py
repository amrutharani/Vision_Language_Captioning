import json, os, random
from collections import Counter

def load_captions(path):
    with open(path) as f:
        return json.load(f)

class Vocab:
    def __init__(self, min_freq=1):
        self.min_freq = min_freq
        self.word2idx = {"<pad>":0, "<sos>":1, "<eos>":2, "<unk>":3}
        self.idx2word = {v:k for k,v in self.word2idx.items()}
    def build(self, captions):
        cnt = Counter()
        for caps in captions.values():
            for c in caps:
                for w in c.lower().split():
                    cnt[w]+=1
        for w, f in cnt.items():
            if f >= self.min_freq and w not in self.word2idx:
                idx = len(self.word2idx)
                self.word2idx[w]=idx
                self.idx2word[idx]=w
    def encode(self, text, max_len=15):
        tokens = text.lower().split()
        ids = [self.word2idx.get(w, self.word2idx["<unk>"]) for w in tokens]
        ids = [self.word2idx["<sos>"]] + ids + [self.word2idx["<eos>"]]
        if len(ids) < max_len:
            ids += [self.word2idx["<pad>"]] * (max_len - len(ids))
        return ids[:max_len]
    def decode(self, ids):
        words = []
        for i in ids:
            if i==self.word2idx["<eos>"]: break
            if i in self.idx2word and i>=4:
                words.append(self.idx2word[i])
        return " ".join(words)
