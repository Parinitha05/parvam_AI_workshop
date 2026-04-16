import os
import joblib
import numpy as np
import streamlit as st


@st.cache_resource
def load_model(path: str):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Model file not found: {path}")
    data = joblib.load(path)
    # expected keys: 'pipeline', 'label_encoder'
    pipeline = data.get("pipeline") if isinstance(data, dict) else data
    label_encoder = data.get("label_encoder") if isinstance(data, dict) else None
    return pipeline, label_encoder


def predict_text(pipeline, label_encoder, text: str):
    pred_idx = pipeline.predict([text])[0]
    if label_encoder is not None:
        pred_label = label_encoder.inverse_transform([pred_idx])[0]
    else:
        pred_label = str(pred_idx)

    probs = None
    if hasattr(pipeline, "predict_proba"):
        proba = pipeline.predict_proba([text])[0]
        classes = None
        if label_encoder is not None:
            classes = label_encoder.inverse_transform(np.arange(len(proba)))
        else:
            classes = [str(i) for i in range(len(proba))]
        probs = sorted(zip(classes, proba), key=lambda x: x[1], reverse=True)

    return pred_label, probs


def main():
    st.set_page_config(page_title="Emotion Classifier", layout="centered")
    st.title("Emotion classifier — test trained model")

    default_model_path = os.path.join(os.path.dirname(__file__), "model.joblib")
    model_path = st.text_input("Model path", value=default_model_path)

    if st.button("Load model"):
        try:
            pipeline, label_encoder = load_model(model_path)
            st.success(f"Loaded model from {model_path}")
            st.session_state.pipeline = pipeline
            st.session_state.label_encoder = label_encoder
        except Exception as e:
            st.error(f"Failed to load model: {e}")

    if "pipeline" in st.session_state:
        pipeline = st.session_state.pipeline
        label_encoder = st.session_state.label_encoder

        st.subheader("Type text to classify")
        text = st.text_area("Input text", height=120)

        col1, col2 = st.columns([1, 1])
        with col1:
            if st.button("Predict"):
                if not text.strip():
                    st.warning("Please enter some text to classify.")
                else:
                    pred_label, probs = predict_text(pipeline, label_encoder, text)
                    st.markdown("**Predicted label:**")
                    st.success(pred_label)
                    if probs:
                        st.markdown("**Class probabilities (top 5):**")
                        for lbl, p in probs[:5]:
                            st.write(f"{lbl}: {p:.3f}")

        with col2:
            st.subheader("Example inputs")
            examples = [
                "i feel so sad and hopeless",
                "i am so excited and happy about this",
                "i am furious and angry at what happened",
                "i love spending time with my family",
                "this scares me and i am afraid"
            ]
            choice = st.selectbox("Pick an example", options=["(none)"] + examples)
            if choice and choice != "(none)":
                st.write("Example text:")
                st.write(choice)
                if st.button("Use example"):
                    st.session_state["input_text"] = choice
                    st.experimental_rerun()

        # if example was chosen populate the text area (Streamlit idiosyncracy)
        if "input_text" in st.session_state and st.session_state.get("input_text"):
            st.experimental_set_query_params()  # no-op to avoid warning
            st.text_area("Input text", value=st.session_state["input_text"], height=120)

    else:
        st.info("Load the trained model first (click 'Load model'). Default path points to `model.joblib` in the repo.")


if __name__ == "__main__":
    main()
