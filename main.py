from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from predictor import SentimentPredictor


app = FastAPI(
    title="GRU Sentiment Analysis API",
    description="An API for predicting sentiment in IMDB movie reviews using a trained GRU model."
)

predictor = None


@app.on_event("startup")
def load_model():
    global predictor
    predictor = SentimentPredictor()


class ReviewRequest(BaseModel):
    text: str = Field(min_length=1)


@app.get("/")
def home():
    return {
        "name": "GRU Sentiment Analysis API",
        "description": "Predicts whether a movie review is positive or negative."
    }


@app.get("/health")
def health():
    return {
        "status": "healthy"
    }


@app.post("/predict")
def predict_sentiment(request: ReviewRequest):
    try:
        label, probability = predictor.predict(request.text)

        return {
            "label": label,
            "probability": probability
        }

    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))