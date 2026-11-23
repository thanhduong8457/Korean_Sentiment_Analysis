"""Character-level GRU with the same inputs and classifier size as the LSTM."""

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from .lstm import EMBEDDING_SIZE, HIDDEN_SIZE, PAD


class SentimentGRU(nn.Module):
    def __init__(self, vocab_size, embedding_size=EMBEDDING_SIZE, hidden_size=HIDDEN_SIZE):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_size, padding_idx=PAD)
        self.gru = nn.GRU(embedding_size, hidden_size, batch_first=True)
        self.classifier = nn.Linear(hidden_size, 2)

    def forward(self, tokens, lengths):
        embedded = self.embedding(tokens)
        packed = pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, hidden = self.gru(packed)
        return self.classifier(hidden[-1])


def load_checkpoint(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = SentimentGRU(len(saved["vocab"]) + 2, saved["embedding_size"], saved["hidden_size"])
    model.load_state_dict(saved["state_dict"])
    model.eval()
    return model, saved
