from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

FEATURES = ["BALANCE", "BALANCE_FREQUENCY", "PURCHASES", "ONEOFF_PURCHASES",
            "INSTALLMENTS_PURCHASES", "CASH_ADVANCE", "PURCHASES_FREQUENCY",
            "ONEOFF_PURCHASES_FREQUENCY", "PURCHASES_INSTALLMENTS_FREQUENCY",
            "CASH_ADVANCE_FREQUENCY", "CASH_ADVANCE_TRX", "PURCHASES_TRX",
            "CREDIT_LIMIT", "PAYMENTS", "MINIMUM_PAYMENTS", "PRC_FULL_PAYMENT", "TENURE"]
DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "Credit_card.csv"

st.set_page_config(page_title="Customer Segmentation", page_icon="💳", layout="wide")
st.title("💳 Credit Card Customer Segmentation")
st.write("K-Means groups customers by behaviour. There is no target label — the algorithm discovers the segments.")

# ---------- load data ----------
uploaded = st.sidebar.file_uploader("Upload Credit_card.csv", type="csv")
if uploaded is not None:
    raw = pd.read_csv(uploaded)
elif DATA_FILE.exists():
    raw = pd.read_csv(DATA_FILE)
else:
    st.warning("No data yet. Upload the **Credit Card Dataset for Clustering** CSV in the sidebar "
               "(Kaggle: *arjunbhasin2013/ccdata*), or save it as `data/Credit_card.csv`.")
    st.stop()

missing = [c for c in FEATURES if c not in raw.columns]
if missing:
    st.error(f"CSV is missing expected columns: {missing}")
    st.stop()


@st.cache_data
def prepare(df: pd.DataFrame):
    df = df.drop_duplicates().reset_index(drop=True)
    data = df[FEATURES].copy()
    data = data.fillna(data.median())                       # median imputation, as in the notebook
    X = StandardScaler().fit_transform(data)                # scaling is essential for K-Means
    return df, X


@st.cache_data
def fit_kmeans(X, k: int):
    return KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(X)


@st.cache_data
def k_scan(X):
    ks, inertia, sil = list(range(2, 9)), [], []
    for k in ks:
        km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X)
        inertia.append(km.inertia_)
        sil.append(silhouette_score(X, km.labels_, sample_size=min(3000, len(X)), random_state=42))
    return ks, inertia, sil


df, X = prepare(raw)
k = st.sidebar.slider("Number of segments (K)", 2, 8, 4)
labels = fit_kmeans(X, k)
df = df.assign(Cluster=labels)

st.caption(f"{len(df):,} customers · {len(FEATURES)} behavioural features")

tab_seg, tab_k, tab_viz, tab_dl = st.tabs(["🧩 Segments", "📐 Choose K", "🗺 2D map", "⬇ Download"])

with tab_seg:
    left, right = st.columns([1, 2])
    with left:
        st.subheader("Customers per segment")
        st.bar_chart(df["Cluster"].value_counts().sort_index())
    with right:
        st.subheader("Segment profile (average values)")
        profile = df.groupby("Cluster")[FEATURES].mean().round(1)
        st.dataframe(profile, use_container_width=True)
    st.caption("Compare each row to label it: high PURCHASES + PURCHASES_TRX → big spenders; "
               "high CASH_ADVANCE + BALANCE → cash-advance users; low PURCHASES_FREQUENCY → low activity.")

with tab_k:
    ks, inertia, sil = k_scan(X)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot(ks, inertia, "o-", color="#0B6E7F"); ax[0].set_title("Elbow method")
    ax[0].set_xlabel("K"); ax[0].set_ylabel("inertia")
    ax[1].plot(ks, sil, "o-", color="#E8A13A"); ax[1].set_title("Silhouette score")
    ax[1].set_xlabel("K"); ax[1].set_ylabel("score")
    plt.tight_layout()
    st.pyplot(fig)
    st.caption("Look for the elbow where inertia stops dropping sharply; higher silhouette = better separated.")

with tab_viz:
    pts = PCA(n_components=2).fit_transform(X)
    fig, ax = plt.subplots(figsize=(7, 5))
    sc = ax.scatter(pts[:, 0], pts[:, 1], c=labels, cmap="tab10", s=6, alpha=0.5)
    ax.set_title("Customer segments (PCA 2D view)")
    ax.set_xlabel("component 1"); ax.set_ylabel("component 2")
    ax.legend(*sc.legend_elements(), title="Cluster", loc="best")
    plt.tight_layout()
    st.pyplot(fig)

with tab_dl:
    st.dataframe(df.head(50), use_container_width=True)
    st.download_button("Download customers with segment labels (CSV)",
                       df.to_csv(index=False).encode(), "customers_segmented.csv", "text/csv")
