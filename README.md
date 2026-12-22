# AI Customer Feedback Analyzer

A beginner-friendly NLP application for analyzing English customer feedback using TF-IDF, logistic regression and a pretrained FLAN-T5 generative model.

## Features
- Positive, neutral and negative sentiment classification
- Product, delivery and service topic classification
- TF-IDF keyword extraction
- Optional generative summary
- Held-out accuracy and macro F1 metrics

## Setup
Use Python 3.10 or 3.11.
```bash
pip install -r requirements.txt
streamlit run app.py
```
The summary model downloads on first use. Internet access is required for that download.

## Data and limitations
The bundled dataset is synthetic demonstration data, not real customer records. Evaluation on this small dataset does not establish real-world accuracy. Generated summaries may omit or distort details. Review outputs before use.
