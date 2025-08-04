import gradio as gr
import torch
from transformers import BertTokenizer
from model import FakeNewsClassifier

# Load model and tokenizer
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = FakeNewsClassifier().to(DEVICE)
model.load_state_dict(torch.load("models/bert_fakenews.pt", map_location=DEVICE))
model.eval()

tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

# Prediction function
def predict_news(text):
    encoding = tokenizer.encode_plus(
        text,
        add_special_tokens=True,
        max_length=512,
        padding="max_length",
        truncation=True,
        return_attention_mask=True,
        return_tensors="pt"
    )

    input_ids = encoding["input_ids"].to(DEVICE)
    attention_mask = encoding["attention_mask"].to(DEVICE)

    with torch.no_grad():
        outputs = model(input_ids, attention_mask)
        pred = torch.argmax(outputs, dim=1).item()

    label = "🛑 FAKE NEWS" if pred == 1 else "✅ REAL NEWS"
    return label

# Custom CSS for newspaper theme
custom_css = """
body {
    background-color: #fdf6e3;
    font-family: 'Times New Roman', serif;
    color: #222;
}
h1, h2 {
    text-align: center;
    border-bottom: 2px solid #222;
    padding-bottom: 5px;
}
textarea {
    border: 2px solid #222 !important;
    background-color: #fffaf0 !important;
    font-family: 'Times New Roman', serif !important;
    font-size: 16px !important;
}
.output-text {
    font-weight: bold;
    font-size: 20px;
    text-align: center;
    padding: 10px;
    border: 2px dashed #222;
    background-color: #fff;
}
"""

# Launch Gradio app
gr.Interface(
    fn=predict_news,
    inputs=gr.Textbox(lines=10, placeholder="Paste a news article or headline here...", label="📰 Article Text"),
    outputs=gr.Textbox(label="🧾 Verdict", elem_classes=["output-text"]),
    title="🗞️ The Truth Tribune",
    description="A vintage-style fake news detector powered by BERT. Enter a headline or article to reveal the truth.",
    theme="default",
    css=custom_css
).launch()