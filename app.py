import re
import joblib
import streamlit as st
from text_utils import clean_text

st.set_page_config(page_title="Fashion Review Analytics", page_icon="👗", layout="centered")

@st.cache_resource
def load_pipeline():
    return joblib.load("recommend_pipeline.pkl")

pipeline = load_pipeline()

st.title("👗 Fashion Review Analytics")
st.write("Analyse a clothing review and estimate whether the customer would recommend the product.")

with st.sidebar:
    st.header("Example reviews")
    st.caption("Positive: Beautiful fabric, perfect fit and very comfortable.")
    st.caption("Negative: Cheap material, poor stitching and runs very small.")
    st.caption("Mixed: Lovely colour but the sleeves are too tight.")
    st.divider()
    st.subheader("About this project")
    st.write("A practical NLP project using text cleaning, TF-IDF n-grams and Logistic Regression.")
    threshold = st.slider("Send to quality team threshold", 0.0, 1.0, 0.5, 0.05)

title = st.text_input("Review title")
review = st.text_area("Review text", height=160, placeholder="Paste the customer's review here...")
if st.button("Analyse", type="primary"):
    if not review.strip():
        st.warning("Please enter a review")
    else:
        full_text = f"{title} {review}".strip()
        cleaned = clean_text(full_text)
        probs = pipeline.predict_proba([cleaned])[0]
        classes = list(pipeline.classes_)
        prob_recommend = float(probs[classes.index(1)])
        prob_not = float(probs[classes.index(0)])
        prediction = int(prob_recommend >= prob_not)

        if prediction == 1:
            st.success("Customer would recommend ✅")
        else:
            st.error("Customer would NOT recommend ⚠️")

        st.metric("Probability of recommending", f"{prob_recommend*100:.1f}%")
        st.progress(prob_recommend)
        if prob_not >= threshold:
            st.warning("Send to quality team")

        words = re.findall(r"\b\w+\b", full_text)
        exclamations = full_text.count("!")
        caps_words = re.findall(r"\b[A-Z]{3,}\b", full_text)
        st.subheader("Review statistics")
        c1,c2,c3 = st.columns(3)
        c1.metric("Word count", len(words))
        c2.metric("Exclamation marks", exclamations)
        c3.metric("ALL-CAPS words", len(caps_words))
        with st.expander("Show cleaned review"):
            st.write(cleaned)
