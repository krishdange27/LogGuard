from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    event_sequence: str = Field(
        min_length=1,
        description="HDFS event sequence in the model's encoded event format.",
    )


class PredictionResponse(BaseModel):
    anomaly_score: float
    threshold: float
    prediction: str
