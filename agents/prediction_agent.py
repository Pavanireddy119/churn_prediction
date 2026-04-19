import joblib
import numpy as np
import logging

class PredictionAgent:
    def __init__(self, model_path, scaler=None):
        self.model = joblib.load(model_path)
        self.scaler = scaler
        self.logger = logging.getLogger("PredictionAgent")

    def predict(self, input_data):
        self.logger.info("Predicting churn for new customer...")
        if self.scaler:
            input_data = self.scaler.transform([input_data])
        else:
            input_data = np.array([input_data])
        prob = self.model.predict_proba(input_data)[0][1]
        result = "Churn" if prob > 0.5 else "Not Churn"
        return {"probability": prob, "result": result}
