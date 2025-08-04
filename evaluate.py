import torch
from torch.utils.data import DataLoader
from model import FakeNewsClassifier
from dataset import FakeNewsDataset
from sklearn.metrics import classification_report

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load test data
test_dataset = FakeNewsDataset("data/test.csv")
test_loader = DataLoader(test_dataset, batch_size=16)

# Load trained model
model = FakeNewsClassifier().to(DEVICE)
model.load_state_dict(torch.load("models/bert_fakenews.pt"))
model.eval()

all_preds = []
all_labels = []

with torch.no_grad():
    for batch in test_loader:
        input_ids = batch['input_ids'].to(DEVICE)
        attention_mask = batch['attention_mask'].to(DEVICE)
        labels = batch['labels'].to(DEVICE)

        outputs = model(input_ids, attention_mask)
        preds = torch.argmax(outputs, dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

print(classification_report(all_labels, all_preds, target_names=["Real", "Fake"]))