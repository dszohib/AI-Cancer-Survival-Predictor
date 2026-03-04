import joblib
import numpy as np

def predict(patient_features):
    model = joblib.load("models/model.pkl")
    scaler = joblib.load("models/scaler.pkl")

    features_scaled = scaler.transform([patient_features])
    prediction = model.predict(features_scaled)[0]
    probability = model.predict_proba(features_scaled)[0][1]

    return prediction, probability

if __name__ == "__main__":
    sample_patient = [55, 3.2, 2, 2, 1]
    pred, prob = predict(sample_patient)

    print("Survival Prediction (1=Survived):", pred)
    print("Survival Probability:", round(prob,3))