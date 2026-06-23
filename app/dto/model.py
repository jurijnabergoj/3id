from pydantic import BaseModel


class Candidate(BaseModel):
    rank: int
    species_id: str
    scientific_name: str
    score: float

class PredictionResponse(BaseModel):
    prediction_id: str
    is_rejected: bool
    model_version: str
    candidates: list[Candidate]
