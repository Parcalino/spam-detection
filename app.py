from pathlib import Path
import joblib
import streamlit as st

BASE = Path(__file__).resolve().parent
@st.cache_resource
def load_model():
    return joblib.load(BASE / "spam_detection_pipeline.joblib")
model = load_model()
st.set_page_config(page_title="Spam Detection", page_icon="📨")
st.title("Spam Detection")
st.write("Mesaji yaz; spam mi normal mi oldugunu siniflandiralim.")
text = st.text_area("Mesaj", height=180, placeholder="Mesajinizi buraya yazin...")
if st.button("Mesaji siniflandir", type="primary"):
    if not text.strip():
        st.warning("Once bir mesaj gir.")
    else:
        result = model.predict([text])[0]
        st.success("SPAM" if result == "spam" else "Normal mesaj")
        if hasattr(model, "predict_proba"):
            st.metric("Model guveni", f"{model.predict_proba([text]).max() * 100:.1f}%")

