import streamlit as st
from model import FakeNewsClassifier  # adjust if needed
import torch
from transformers import BertTokenizer

tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")


# Load model
model = FakeNewsClassifier()
model.load_state_dict(torch.load("models/bert_fakenews.pt", map_location=torch.device('cpu')))
model.eval()

# Prediction function
def predict(text):
    # Replace with your actual preprocessing/tokenization
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs, dim=1)
        pred = torch.argmax(probs, dim=1).item()
        label = "Real" if pred == 0 else "Fake"
        confidence = probs[0][pred].item()
        return label, confidence

# Streamlit UI
st.title("📰 Fake News Detector")
user_input = st.text_area("Enter a news headline or article:")

if st.button("Analyze"):
    if user_input.strip():
        label, confidence = predict(user_input)
        st.success(f"Prediction: **{label}**")
        st.info(f"Confidence: **{confidence:.2f}**")
    else:
        st.warning("Please enter some text.")