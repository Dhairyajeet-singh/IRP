import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class Transformer(nn.Module):
    def __init__(self, d_model, nhead, num_encoder_layer, num_decoder_layer, dropout, activation):
        self.d_model = d_model
        self.nhead = nhead
        self.num_encoder_layer = num_encoder_layer
        self.num_decoder_layer = num_decoder_layer
        self.dropout = dropout
        self.activation = activation

class Tokenizer:
    def __init__(self, vocab_size):
        self.vocab_size = vocab_size
        self.vocab = {}
        self.inverse_vocab = {}
        self.merge = {}
        self.specials = ['<pad>', '<unk>', '<bos>', '<eos>']

        # --- helpers ---
    def _pre_tokenize(self, text):
        """text -> list of word strings (boundary marker attached)"""
        return [m + "</w>" for m in text.split()]

    def _get_word_freqs(self, corpus):
        """-> {word: count}"""
        word_freqs = {}
        for text in self._pre_tokenize(corpus):
            if text in word_freqs:
                word_freqs[text] += 1
            else:
                word_freqs[text] = 1
        return word_freqs
    MARKER = "</w>"

    def _get_word(self, word):
        return list(word.removesuffix(self.MARKER)) + [self.MARKER]
    def _build_initial_vocab(self, word_freqs):
        """specials first (ids 0..n), then sorted alphabet. Sets vocab/inverse_vocab."""
        self.vocab = {s: i for i, s in enumerate(self.specials)}
        self.inverse_vocab = {i: s for i, s in enumerate(self.specials)}
        alphabet = set()
        for m in word_freqs:
            alphabet.update(self._get_word(m))
        alphabet = sorted(alphabet)
        for sym in alphabet:
            self.vocab[sym] = len(self.vocab)
            self.inverse_vocab[len(self.inverse_vocab)] = sym

    def _count_pairs(self, splits, word_freqs):
        """-> {(a, b): total_count}, weighted by word frequency"""
        print(word_freqs)
        counts = {}
        for word, symbols in splits.items():
            freq = word_freqs[word]
            for i in range(len(symbols)-1):
                pair = (symbols[i], symbols[i+1])
                counts[pair] = counts.get(pair, 0) + freq
        return counts
    def _merge_pair(self, pair, splits):
        """-> new splits with every occurrence of pair collapsed"""
        new_splits={}
        for word, symbols in splits.items():
            out = []
            i=0
            while i< len(symbols):
                if i<len(symbols)-1 and (symbols[i], symbols[i+1])==pair:
                    out.append(symbols[i]+symbols[i+1])
                    i+=2
                else:
                    out.append(symbols[i])
                    i+=1
            new_splits[word] = out
        print(new_splits)
        return new_splits
    def test(self):
        self._merge_pair(("e","s"), {"newest</w>": ["n","e","w","e","s","t","</w>"]})

    def train(self, corpus):
        word_freqs = self._get_word_freqs(corpus)
        self._build_initial_vocab(word_freqs)
        splits = { word: self._get_word(word) for word in word_freqs}
        num_merges = self.vocab_size - len(self.vocab)
        if num_merges <=0:
            raise ValueError(f"vocab_size {self.vocab_size} too small, alphabet + specials is {len(self.vocab)}")
        for rank in range(num_merges):
            pair_counts = self._count_pairs(splits, word_freqs)
            if not pair_counts:
                break
            best = max(pair_counts, key=pair_counts.get)
            if pair_counts[best] < 2:
                break
            splits = self._merge_pair(best, splits)
            self.merge[best] = rank
            new_token = best[0] + best[1]
            self.vocab[new_token] = len(self.vocab)
            self.inverse_vocab[len(self.inverse_vocab)] = new_token

    def encode(self,text):
        ids = []
        for word in self._pre_tokenize(text):
            symbols = self._get_word(word)

            while len(symbols) > 1:
                pairs = [(symbols[i], symbols[i+1]) for i in range(len(symbols) - 1)]
                candidates = [p for p in pairs if p in self.merge]
                if not candidates:
                    break
                best = min(candidates, key=lambda p: self.merge[p])
                symbols = self._merge_pair(best, {word: symbols})[word]

            for sym in symbols:
                ids.append(self.vocab.get(sym, self.vocab["<unk>"]))
        return ids

    def decode(self, ids, skip_special=True):
        tokens = []
        for i in ids:
            tok = self.inverse_vocab[i]
            if skip_special and tok in self.specials:
                continue
            tokens.append(tok)
        return "".join(tokens).replace(self.MARKER, " ").strip()



transformer = Transformer(d_model=512, nhead=8, num_encoder_layer=6, num_decoder_layer=6, dropout=0.1, activation='relu')
with open("corpus.txt", encoding="utf-8") as f:
    corpus = f.read()

tok = Tokenizer(vocab_size=1200)
tok.train(corpus)

print(tok.decode(tok.encode("the queen said")))
print(tok.decode(tok.encode("the lowest curious rabbit went underground")))
print(tok.encode("日本語"))