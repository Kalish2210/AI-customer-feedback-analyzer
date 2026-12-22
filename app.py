from pathlib import Path
import pandas as pd
import streamlit as st
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

@st.cache_resource
def train_models():
    data = pd.read_csv(Path(__file__).with_name("data.csv"))
    models, metrics = {}, {}
    for target in ("sentiment", "category"):
        x_train, x_test, y_train, y_test = train_test_split(
            data.text, data[target], test_size=0.33,
            random_state=42, stratify=data[target])
        model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)),
                              LogisticRegression(max_iter=500))
        model.fit(x_train, y_train)
        pred = model.predict(x_test)
        metrics[target] = (accuracy_score(y_test, pred),
                           f1_score(y_test, pred, average="macro"))
        model.fit(data.text, data[target])
        models[target] = model
    return models, metrics

@st.cache_resource
def load_generator():
    from transformers import pipeline
    return pipeline("text2text-generation", model="google/flan-t5-small", device=-1)

st.set_page_config(page_title="AI Customer Feedback Analyzer")
st.title("AI Customer Feedback Analyzer")
st.caption("NLP and generative AI demonstration")
models, metrics = train_models()
feedback = st.text_area("Enter English customer feedback")
generate = st.checkbox("Generate AI summary (downloads model on first use)")
if st.button("Analyze"):
    if not feedback.strip():
        st.warning("Enter feedback first.")
    else:
        for target, model in models.items():
            st.write(target.title() + ":", model.predict([feedback])[0].title())
        vectorizer = models["category"].named_steps["tfidfvectorizer"]
        scores = vectorizer.transform([feedback]).toarray()[0]
        terms = vectorizer.get_feature_names_out()
        keywords = [terms[i] for i in scores.argsort()[::-1][:5] if scores[i] > 0]
        st.write("Keywords:", ", ".join(keywords) or "No known keywords")
        if generate:
            try:
                result = load_generator()("Summarize this customer feedback: " + feedback,
                                          max_new_tokens=80, truncation=True, do_sample=False)
                st.write("Summary:", result[0]["generated_text"])
            except Exception as exc:
                st.error(f"Summary unavailable: {exc}")
with st.expander("Demonstration model evaluation"):
    for target, (accuracy, f1) in metrics.items():
        st.write(f"{target}: accuracy {accuracy:.2f}, macro F1 {f1:.2f}")
    st.caption("Small synthetic dataset; not a production benchmark.")
