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
    def pre_tokenize(self, text):
        """text -> list of word strings (boundary marker attached)"""
        return [m + "</w>" for m in text.split(" ")]

    def _get_word_freqs(self, corpus):
        """-> {word: count}"""

    def _build_initial_vocab(self, word_freqs):
        """specials first (ids 0..n), then sorted alphabet. Sets vocab/inverse_vocab."""

    def _count_pairs(self, splits, word_freqs):
        """-> {(a, b): total_count}, weighted by word frequency"""

    def _merge_pair(self, pair, splits):
        """-> new splits with every occurrence of pair collapsed"""

    def train(self, corpus):
        "H"

    def encode(self,text):
        "h"

    def decode(self, ids):
        "h"



transformer = Transformer(d_model=512, nhead=8, num_encoder_layer=6, num_decoder_layer=6, dropout=0.1, activation='relu')
tokenizer = Tokenizer(vocab_size=10000)
tokenizer.pre_tokenize("low low low low low lower lower newest newest newest newest newest newest widest widest widest")
        