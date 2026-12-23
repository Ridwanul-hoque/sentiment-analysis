import json
import re
from pathlib import Path

import torch

from model import GRUModel


BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"


class SentimentPredictor:
    def __init__(self):
        with open(ARTIFACTS_DIR / "config.json", "r") as f:
            self.config = json.load(f)

        with open(ARTIFACTS_DIR / "word2idx.json", "r") as f:
            self.word2idx = json.load(f)

        self.device = torch.device("cpu")

        self.model = GRUModel(
            vocab_size=self.config["vocab_size"],
            embed_dim=self.config["embed_dim"],
            hidden_size=self.config["hidden_size"],
            num_layers=self.config["num_layers"]
        )

        self.model.load_state_dict(
            torch.load(
                ARTIFACTS_DIR / "gru_model.pt",
                map_location="cpu",
                weights_only=True
            )
        )

        self.model.to(self.device)
        self.model.eval()

    def tokenize(self, text):
        text = text.lower()
        text = re.sub(r"<[^>]+>", " ", text)
        words = re.findall(r"[a-z]+(?:'[a-z]+)?", text)

        return words

    def encode_review(self, text):
        max_len = self.config["max_len"]

        words = self.tokenize(text)[:max_len]

        ids = [self.word2idx.get(word, 1) for word in words]

        length = len(ids)

        ids = ids + [0] * (max_len - length)

        return ids, length

    def predict(self, text):
        ids, length = self.encode_review(text)

        if length == 0:
            raise ValueError("Review must contain at least one valid word.")

        ids = torch.tensor(
            [ids],
            dtype=torch.long
        ).to(self.device)

        lengths = torch.tensor(
            [length],
            dtype=torch.long
        ).to(self.device)

        with torch.inference_mode():
            logit = self.model(ids, lengths)[0]
            positive_probability = torch.sigmoid(logit).item()

        if positive_probability >= 0.5:
            label = "POSITIVE"
            probability = positive_probability
        else:
            label = "NEGATIVE"
            probability = 1 - positive_probability

        return label, probability