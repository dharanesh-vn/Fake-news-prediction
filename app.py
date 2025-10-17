import torch
import shap
import streamlit as st
import numpy as np
from transformers import BertTokenizer, BertForSequenceClassification

# ==========================
# CONFIGURATION
# ==========================
MODEL_PATH = r"D:/ML_Project/models/fine_tuned_bert"
MAX_LEN = 128

# ==========================
# LOAD MODEL & TOKENIZER
# ==========================
@st.cache_resource
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = BertTokenizer.from_pretrained(MODEL_PATH)
    model = BertForSequenceClassification.from_pretrained(MODEL_PATH)
    model.to(device)
    model.eval()
    return tokenizer, model, device

tokenizer, model, device = load_model()

st.set_page_config(page_title="Fake News Detector", layout="centered")
st.title("📰 Fake News Detector with SHAP Explainability")

# ==========================
# PREDICTION FUNCTION
# ==========================
def predict_news(text):
    encoding = tokenizer.encode_plus(
        text,
        add_special_tokens=True,
        max_length=MAX_LEN,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    input_ids = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)

    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        probs = torch.softmax(outputs.logits, dim=-1).cpu().numpy()[0]
        pred = np.argmax(probs)
    label = "Fake" if pred == 1 else "Real"
    confidence = probs[pred]
    return label, confidence, probs, input_ids

# ==========================
# SHAP EXPLAINER (Deep on embeddings)
# ==========================
@st.cache_resource
def load_shap_explainer():
    # Background texts for SHAP
    background_texts = [
        "Breaking news from a local source.",
        "Government announces new policy today.",
        "Scientists discover water on Mars.",
        "The economy shows signs of recovery."
    ]
    background_encoding = tokenizer(
        background_texts,
        padding="max_length",
        truncation=True,
        max_length=MAX_LEN,
        return_tensors="pt"
    )
    background_input_ids = background_encoding["input_ids"].to(device)
    background_embeds = model.bert.embeddings.word_embeddings(background_input_ids)

    # Wrap model to accept embeddings
    class BertEmbeddingWrapper(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, input_embeds):
            attention_mask = torch.ones(input_embeds.shape[:-1], device=input_embeds.device)
            outputs = self.model(
                inputs_embeds=input_embeds,
                attention_mask=attention_mask
            )
            return outputs.logits

    wrapped_model = BertEmbeddingWrapper(model)
    explainer = shap.DeepExplainer(wrapped_model, background_embeds)
    return explainer

explainer = load_shap_explainer()

# ==========================
# STREAMLIT UI
# ==========================
user_text = st.text_area(
    "🖋️ Enter News Text Below:", height=150, placeholder="Paste or type your news article here..."
)

if st.button("🔍 Analyze"):
    if not user_text.strip():
        st.warning("Please enter some text first.")
    else:
        # --- Prediction ---
        label, confidence, probs, input_ids = predict_news(user_text)
        st.markdown(f"### ✅ Prediction: **{label}** (Confidence: {confidence:.2f})")
        st.progress(float(confidence))

        # --- SHAP Explanation ---
        st.markdown("### 🧩 Word-level SHAP Explanation")
        with st.spinner("Generating explanation..."):
            # Compute embeddings for user input
            input_embeds = model.bert.embeddings.word_embeddings(input_ids)

            # Compute SHAP values (disable additivity check)
            shap_values = explainer.shap_values(input_embeds, check_additivity=False)

            # Safe handling for binary/single output
            pred_class = 1 if label == "Fake" else 0
            if isinstance(shap_values, list):
                token_shap = shap_values[pred_class][0]  # first sample
            else:
                token_shap = shap_values[0]  # first sample

            tokens = tokenizer.convert_ids_to_tokens(input_ids[0].cpu().numpy())

            # Normalize SHAP scores for color intensity
            max_abs = np.max(np.abs(token_shap)) + 1e-8
            norm_shap = token_shap / max_abs

            # Build colored HTML for Streamlit
            html = ""
            for word, val in zip(tokens, norm_shap):
                if word in ["[PAD]", "[CLS]", "[SEP]"]:
                    continue
                color = f"rgba(0,255,0,{val:.2f})" if val > 0 else f"rgba(255,0,0,{abs(val):.2f})"
                html += f"<span style='background-color:{color}; padding:2px; margin:1px; border-radius:4px;'>{word}</span> "
            st.markdown(html, unsafe_allow_html=True)
            st.caption("🟩 Positive → pushes toward **Fake**, 🟥 Negative → pushes toward **Real**")

st.markdown("---")
st.caption("Developed by King 👑 — Powered by BERT + SHAP + Streamlit")
