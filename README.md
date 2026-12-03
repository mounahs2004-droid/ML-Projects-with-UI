# 🤖 Machine Learning Projects — Interactive UI

A small [Streamlit](https://streamlit.io) app that turns two notebooks into interactive demos.

| Project | Type | What the app does |
|---|---|---|
| 🌸 Iris Flower Classifier | Supervised (classification) | Enter measurements → 5 models predict the species; compare accuracy |
| 💳 Customer Segmentation | Unsupervised (K-Means) | Upload customer data → choose K → explore segment profiles, elbow/silhouette, PCA map |

## Run locally

```bash
git clone https://github.com/<your-username>/ml-projects-ui.git
cd ml-projects-ui
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Data

- **Iris:** `data/Iris.csv` is included (falls back to scikit-learn's built-in copy if missing).
- **Credit card:** `data/Credit_card.csv` is included (source: [Kaggle Credit Card Dataset for Clustering](https://www.kaggle.com/datasets/arjunbhasin2013/ccdata)). You can also upload your own CSV in the app sidebar.

## Project structure

```
app.py                         # home page
pages/1_Iris_Classifier.py     # supervised learning demo
pages/2_Customer_Segmentation.py  # K-Means demo
notebooks/                     # original analysis notebooks
data/                          # datasets
requirements.txt
```

## Live demo
Add your Streamlit Community Cloud link here after deploying.
