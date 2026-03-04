import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, RocCurveDisplay

def evaluate():
    df = pd.read_csv("data/cancer_survival.csv")

    X = df.drop("survived_5_years", axis=1).values
    y = df["survived_5_years"].values

    model = joblib.load("models/model.pkl")
    scaler = joblib.load("models/scaler.pkl")

    X_scaled = scaler.transform(X)

    y_pred = model.predict(X_scaled)
    y_prob = model.predict_proba(X_scaled)[:,1]

    cm = confusion_matrix(y, y_pred)
    disp = ConfusionMatrixDisplay(cm)
    disp.plot()
    plt.title("Confusion Matrix")
    plt.show()

    RocCurveDisplay.from_predictions(y, y_prob)
    plt.title("ROC Curve")
    plt.show()

if __name__ == "__main__":
    evaluate()