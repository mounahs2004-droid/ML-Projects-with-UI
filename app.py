import streamlit as st

st.set_page_config(page_title="ML Projects", page_icon="🤖", layout="wide")

st.title("🤖 Machine Learning Projects")
st.write("Two small projects, each turned into an interactive app. Pick one from the sidebar.")

c1, c2 = st.columns(2)
with c1:
    st.subheader("🌸 Iris Flower Classifier")
    st.write("**Supervised learning.** Enter flower measurements and five different models "
             "predict the species. Compare their accuracy on a held-out test set.")
with c2:
    st.subheader("💳 Customer Segmentation")
    st.write("**Unsupervised learning (K-Means).** Upload credit card customer data, choose "
             "the number of segments, and explore who each segment is.")

st.info("Use the **sidebar** (top-left on mobile) to open a project.")
