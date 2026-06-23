from fastapi import FastAPI

import api.v1.model as model

app = FastAPI()

app.include_router(model.router, prefix="/api/v1/model")
