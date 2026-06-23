from fastapi import APIRouter, Depends

from dependencies import get_prediction_service
from dto.model import PredictionResponse
from fastapi import UploadFile, File

from PIL import Image
import io

from services.prediction import PredictionService

router = APIRouter()


@router.post("/classify", response_model=PredictionResponse)
async def classify_image(
        file: UploadFile = File(...),
        service: PredictionService = Depends(get_prediction_service)
) -> PredictionResponse:
    contents = await file.read()
    img = Image.open(io.BytesIO(contents)).convert("RGB")

    return service.predict(img)
