"""Preprocessing and Random Forest, using the settings from the DS6 notebook."""
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


def train():
    df = pd.read_csv(Path(__file__).parent / "data" / "HR.csv", encoding="utf-8-sig")
    df = df.drop(columns=["EmployeeCount", "EmployeeNumber", "Over18", "StandardHours"])
    x = df.drop(columns="Attrition")
    y = (df["Attrition"] == "Yes").astype(int)
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
    text = [c for c in x if not pd.api.types.is_numeric_dtype(x[c])]
    model = Pipeline([
        ("prepare", ColumnTransformer([("onehot", OneHotEncoder(handle_unknown="ignore"), text)],
                                      remainder="passthrough")),
        ("forest", RandomForestClassifier(n_estimators=100, criterion="gini", max_depth=5, random_state=42)),
    ])
    model.fit(x_train, y_train)
    pred = model.predict(x_test)
    scores = {"accuracy": accuracy_score(y_test, pred), "recall": recall_score(y_test, pred),
              "baseline": 1 - y_test.mean()}
    return model, x, scores
