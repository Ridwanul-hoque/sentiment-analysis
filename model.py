import torch
from torch import nn


class GRUModel(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_size, num_layers):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embed_dim,
            padding_idx=0
        )

        self.rnn = nn.GRU(
            embed_dim,
            hidden_size,
            num_layers=num_layers,
            batch_first=True
        )

        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, ids, lengths):
        vectors = self.embedding(ids)
        outputs, _ = self.rnn(vectors)

        rows = torch.arange(ids.size(0), device=ids.device)
        last_real = outputs[rows, lengths - 1]

        logits = self.fc(last_real)

        return logits.squeeze(1)