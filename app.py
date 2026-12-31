
import re
import html
import json
import unicodedata
import joblib
import numpy as np
import streamlit as st

from pathlib import Path


# =====================================
# 1. Page Configuration
# =====================================

st.set_page_config(
    page_title="News Category Classification",
    page_icon="📰",
    layout="centered"
)


# =====================================
# 2. Project Path
# =====================================

ROOT = Path(__file__).resolve().parent


# =====================================
# 3. Text Preprocessing
# =====================================

def clean_text(text):

    text = html.unescape(str(text))

    text = unicodedata.normalize("NFKC", text)

    text = text.replace("’", "'")

    text = re.sub(r"<[^>]+>", " ", text)

    text = re.sub(
        r"https?://\S+|www\.\S+",
        " ",
        text
    )

    text = text.lower()

    text = re.sub(
        r"\b\d+(?:[.,]\d+)*\b",
        " numtoken ",
        text
    )

    text = unicodedata.normalize("NFKD", text)

    text = "".join(
        c for c in text
        if not unicodedata.combining(c)
    )

    text = re.sub(
        r"[^a-z\s']",
        " ",
        text
    )

    text = re.sub(
        r"(?<![a-z])'|'(?![a-z])",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


# =====================================
# 4. Load Models
# =====================================

@st.cache_resource
def load_model(name):

    if name == "BiLSTM":

        from tensorflow import keras

        return keras.models.load_model(
            ROOT / "models" / "bilstm.keras"
        )

    elif name == "Naive Bayes":

        filename = "tfidf_multinomial_nb.joblib"

    elif name == "Logistic Regression":

        filename = "tfidf_logistic_regression.joblib"

    else:

        raise ValueError("Unknown model selected.")

    return joblib.load(
        ROOT / "models" / filename
    )


# =====================================
# 5. Load Metadata
# =====================================

try:

    metadata = json.loads(
        (ROOT / "models" / "metadata.json").read_text()
    )

except (OSError, ValueError):

    st.error("Model metadata could not be loaded.")
    st.stop()


# =====================================
# 6. Application Interface
# =====================================

st.title("📰 News Category Classification")

st.write(
    "An NLP application that classifies news articles "
    "using Machine Learning and Deep Learning models."
)

st.divider()

st.subheader("News Classification")

names = [
    "Naive Bayes",
    "Logistic Regression",
    "BiLSTM"
]

default_model = metadata.get(
    "selected_model",
    "BiLSTM"
)

if default_model not in names:
    default_model = "BiLSTM"

name = st.selectbox(
    "Select Classification Model",
    names,
    index=names.index(default_model)
)


# =====================================
# 7. News Input
# =====================================

text = st.text_area(
    "Enter News Headline and Description",
    placeholder="Enter your news article here...",
    height=200
)

st.caption(
    "Supported categories: Business, Entertainment, "
    "Sports, Travel, and Wellness."
)


# =====================================
# 8. Prediction
# =====================================

if st.button("Predict News Category", type="primary"):

    if not text.strip():

        st.warning("Please enter news text first.")

    elif len(text) > 10000:

        st.warning("Text is too long. Maximum 10,000 characters.")

    else:

        cleaned = clean_text(text)

        if not cleaned or not re.search(r"[a-z]", cleaned):

            st.warning("Please enter valid English news text.")

        else:

            try:

                with st.spinner("Classifying your news..."):

                    model = load_model(name)

                    if name == "BiLSTM":

                        import tensorflow as tf

                        scores = model.predict(
                            tf.constant([cleaned]),
                            verbose=0
                        )[0]

                        labels = metadata["classes"]

                    else:

                        scores = model.predict_proba(
                            [cleaned]
                        )[0]

                        labels = model.classes_

                    if len(labels) != len(scores):

                        raise ValueError(
                            "Model labels and prediction scores do not match."
                        )

                    idx = int(np.argmax(scores))

                    predicted_category = labels[idx]

                    confidence = float(scores[idx])


                # =====================================
                # 9. Display Prediction
                # =====================================

                st.divider()

                st.subheader("Prediction Result")

                st.success(
                    f"Predicted Category: {predicted_category}"
                )

                st.metric(
                    "Model Confidence",
                    f"{confidence:.2%}"
                )


                # =====================================
                # 10. Category Probabilities
                # =====================================

                st.subheader("Category Probabilities")

                for label, score in sorted(
                    zip(labels, scores),
                    key=lambda x: x[1],
                    reverse=True
                ):

                    st.write(
                        f"**{label}**: {score:.2%}"
                    )

                    st.progress(
                        float(np.clip(score, 0, 1))
                    )

                st.caption(
                    "Confidence scores are model outputs "
                    "and are not calibrated guarantees."
                )

            except Exception as exc:

                st.error(
                    f"Prediction failed: {exc}"
                )


# =====================================
# 11. Footer
# =====================================

st.divider()

st.caption(
    "News Category Classification | NLP Course Project"
)
