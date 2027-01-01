"""Télécharge le dataset Pima et ajoute les noms de colonnes."""
from pathlib import Path
import pandas as pd

URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
COLS = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin",
        "BMI", "DiabetesPedigreeFunction", "Age", "Outcome"]

if __name__ == "__main__":
    df = pd.read_csv(URL, names=COLS)
    df.to_csv(Path(__file__).with_name("diabetes.csv"), index=False)
    print(df.shape)
