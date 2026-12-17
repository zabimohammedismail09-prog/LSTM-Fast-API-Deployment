import joblib
import numpy as np
from tensorflow.keras.models import load_model
from pydantic import BaseModel
from fastapi import FastAPI,HTTPException 
from typing import List

scaler = joblib.load('LSTM_scaler.pkl')
model = load_model('LSTM_model.keras')

app = FastAPI()


class Stock (BaseModel):
    prices : List[float]

@app.get("/")
def home():
    return {"message": "Welcome to the stock Prediction API"}

@app.post("/predict")
def predict(userdata: Stock):
        input_data = np.array(userdata.prices).reshape(-1, 1)
        scaled_data = scaler.transform(input_data)
        reshaped_data = scaled_data.reshape(1,60,1)
        prediction = model.predict(reshaped_data)
        predicted_price = scaler.inverse_transform(prediction)
        return {"predicted_price": float(predicted_price[0][0])}
  