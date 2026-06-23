import uuid
import torch

from dto.model import Candidate, PredictionResponse


class PredictionService:
    def __init__(self, model, classes_map, species_map):
        self.model = model
        self.classes_map = classes_map
        self.species_map = species_map

    def predict(self, img, top_k=3):
        logits = self.model.predict(img)
        probs = torch.softmax(logits, dim=1).squeeze()

        top_probs, top_classes = torch.topk(probs, k=top_k)
        candidates = [Candidate(
            rank=rank + 1,
            species_id=self.classes_map[str(cls.item())],
            scientific_name=self.species_map[str(self.classes_map[str(cls.item())])],
            score=prob.item()
        ) for rank, (prob, cls) in enumerate(zip(top_probs, top_classes))]

        return PredictionResponse(
            prediction_id=str(uuid.uuid4()),
            is_rejected=False,
            model_version="1.0",
            candidates=candidates
        )
