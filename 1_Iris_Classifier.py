from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
FEATURES = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]
DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "Iris.csv"

st.set_page_config(page_title="Iris Classifier", page_icon="🌸")
st.title("🌸 Iris Flower Classifier")


@st.cache_data
def load_data() -> pd.DataFrame:
    """Use the Kaggle Iris.csv if present, otherwise scikit-learn's built-in copy."""
    if DATA_FILE.exists():
        df = pd.read_csv(DATA_FILE)
        df.columns = df.columns.str.strip()
        df = df.drop(columns=[c for c in df.columns if c.lower() == "id"], errors="ignore")
        return df.drop_duplicates().reset_index(drop=True)
    iris = load_iris(as_frame=True)
    df = iris.frame.copy()
    df.columns = FEATURES + ["target"]
    df["Species"] = df["target"].map(dict(enumerate(["Iris-setosa", "Iris-versicolor", "Iris-virginica"])))
    return df.drop(columns="target").drop_duplicates().reset_index(drop=True)


def make_models():
    return {
        "Logistic Regression": Pipeline([("scaler", StandardScaler()),
                                         ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))]),
        "K-Nearest Neighbors": Pipeline([("scaler", StandardScaler()),
                                         ("model", KNeighborsClassifier(n_neighbors=5))]),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
        "Support Vector Machine": Pipeline([("scaler", StandardScaler()),
                                            ("model", SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE))]),
    }


@st.cache_resource
def train_all():
    df = load_data()
    X, y = df[FEATURES], df["Species"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y)
    models, rows = make_models(), []
    for name, model in models.items():
        model.fit(X_train, y_train)
        rows.append({"Model": name, "Accuracy": accuracy_score(y_test, model.predict(X_test))})
    scores = pd.DataFrame(rows).sort_values("Accuracy", ascending=False).reset_index(drop=True)
    return models, scores


df = load_data()
models, scores = train_all()

tab_predict, tab_compare, tab_data = st.tabs(["🔮 Predict", "📊 Compare models", "🗂 Data"])

with tab_predict:
    st.write("Set the measurements (in cm), pick a model, and see the predicted species.")
    model_name = st.selectbox("Model", list(models), index=list(models).index(scores.loc[0, "Model"]))

    cols = st.columns(2)
    values = []
    for i, f in enumerate(FEATURES):
        lo, hi = float(df[f].min()), float(df[f].max())
        values.append(cols[i % 2].slider(f, round(lo - 0.5, 1), round(hi + 0.5, 1),
                                         round(float(df[f].median()), 1), 0.1))

    new_flower = pd.DataFrame([values], columns=FEATURES)
    model = models[model_name]
    pred = model.predict(new_flower)[0]
    st.success(f"Predicted species: **{pred}**")

    if hasattr(model, "predict_proba"):
        proba = pd.Series(model.predict_proba(new_flower)[0], index=model.classes_, name="Probability")
        st.bar_chart(proba)

with tab_compare:
    st.write("Test accuracy of every model on the same stratified 80/20 split.")
    st.dataframe(scores.style.format({"Accuracy": "{:.4f}"}), use_container_width=True, hide_index=True)
    st.bar_chart(scores.set_index("Model")["Accuracy"])
    st.caption(f"Best on this split: **{scores.loc[0, 'Model']}** "
               f"({scores.loc[0, 'Accuracy']:.2%}). Iris is tiny, so results vary with the split.")

with tab_data:
    st.write(f"{len(df)} rows after removing duplicates.")
    st.dataframe(df, use_container_width=True)
    st.write("Samples per species")
    st.bar_chart(df["Species"].value_counts())
