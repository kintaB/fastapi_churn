from fastapi import FastAPI, Query

from dataset import ChurnDataset
from models import FeatureVectorChurn

app = FastAPI()
dataset = ChurnDataset()


@app.get("/")
def root() -> dict[str, str]:
    return {"message": "ml churn service is running"}


@app.post("/predict")
def predict(features: FeatureVectorChurn) -> FeatureVectorChurn:
    return features


@app.get("/dataset/preview")
def dataset_preview(n: int = Query(default=5, ge=1, le=100)) -> list[dict]:
    return dataset.preview(n)


@app.get("/dataset/info")
def dataset_info() -> dict:
    return dataset.info()


@app.get("/dataset/split-info")
def dataset_split_info() -> dict:
    return dataset.get_split_info()
