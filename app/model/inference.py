from .transforms import transform
import torch


class Predictor:

    def __init__(self, model):
        self.model = model

    def predict(self, x):
        x = transform(x)
        x = x.unsqueeze(0)

        self.model.eval()

        with torch.no_grad():
            logits = self.model(x)

        return logits
