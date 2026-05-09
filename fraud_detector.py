import joblib
import numpy as np

class FraudDetector:
    def __init__(self, model_path):
        self.model = joblib.load(model_path)

    def predict(self, amount, time):
        features = np.zeros(30)

        features[0] = time
        features[-1] = amount

        features = features.reshape(1, -1)

        prediction = self.model.predict(features)[0]
        probability = self.model.predict_proba(features)[0][1]

        return prediction, probability