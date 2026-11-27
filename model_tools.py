from pathlib import Path
import math
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent
FEATURES = ["pclass", "sex", "age", "fare"]

def train():
    data = pd.read_csv(ROOT / "data/titanic.csv").dropna()
    data["sex"] = data.sex.map({"female": 1, "male": 0})
    x_train, x_test, y_train, y_test = train_test_split(
        data[FEATURES], data.survived, test_size=.2, random_state=42, stratify=data.survived)
    model = DecisionTreeClassifier(max_depth=4, random_state=42).fit(x_train, y_train)
    joblib.dump(model, ROOT / "model.joblib")
    print(f"Training rows: {len(x_train)}. Held-out accuracy: {model.score(x_test,y_test):.1%}.")
    return model

def predict(model, ticket, sex, age, fare):
    if ticket not in (1, 2, 3) or sex not in ("female", "male"):
        raise ValueError("Select a ticket class and recorded sex.")
    if not all(math.isfinite(v) for v in (age, fare)) or not (0 <= age <= 80 and 0 <= fare <= 513):
        raise ValueError("Choose an age from 0 to 80 and a fare from 0 to 513.")
    row = pd.DataFrame([[ticket, int(sex == "female"), age, fare]], columns=FEATURES)
    return float(model.predict_proba(row)[0, list(model.classes_).index(1)])

if __name__ == "__main__":
    train()
