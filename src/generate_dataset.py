import numpy as np
import pandas as pd
import os

def generate_dataset(n_samples=1000):
    np.random.seed(42)
    os.makedirs("data", exist_ok=True)

    age = np.random.randint(30, 85, n_samples)
    tumor_size = np.random.uniform(0.5, 10, n_samples)  # cm
    lymph_nodes = np.random.randint(0, 20, n_samples)
    stage = np.random.randint(1, 5, n_samples)
    hormone_receptor = np.random.choice([0,1], n_samples)  # 0=Negative, 1=Positive

    # Survival probability formula (synthetic logic)
    survival_score = (
        1
        - 0.02*(age-30)
        - 0.1*tumor_size
        - 0.05*lymph_nodes
        - 0.2*(stage-1)
        + 0.2*hormone_receptor
    )

    survival_prob = 1 / (1 + np.exp(-survival_score))
    survival = (survival_prob > 0.5).astype(int)

    df = pd.DataFrame({
        "age": age,
        "tumor_size_cm": tumor_size,
        "lymph_nodes": lymph_nodes,
        "stage": stage,
        "hormone_receptor_positive": hormone_receptor,
        "survived_5_years": survival
    })

    df.to_csv("data/cancer_survival.csv", index=False)
    print("Dataset generated successfully.")

if __name__ == "__main__":
    generate_dataset()