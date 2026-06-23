from functools import lru_cache

from model.inference import Predictor
from model.model_loader import load_model
from utils.load_species import load_classes_map, load_species_map
from services.prediction import PredictionService


@lru_cache
def get_prediction_service() -> PredictionService:
    model = load_model("weights/efficientnet_b0_model.pt")
    classes_map = load_classes_map()
    species_map = load_species_map()
    predictor = Predictor(model)
    return PredictionService(predictor, classes_map, species_map)
    