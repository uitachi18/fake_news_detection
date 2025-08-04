import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from model import FakeNewsClassifier
from dataset import FakeNewsDataset
from sklearn.metrics import accuracy_score
from tqdm import tqdm
import time
import warnings
import sys
import torch
print("CUDA available:", torch.cuda.is_available())

def handle_exception(exc_type, exc_value, exc_traceback):
    print("❌ Uncaught exception:", exc_value)

sys.excepthook = handle_exception

warnings.filterwarnings("ignore", category=FutureWarning)

# Hyperparameters
BATCH_SIZE = 16
EPOCHS = 3
LR = 2e-5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load data
train_dataset = FakeNewsDataset("data/train.csv")
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

# Initialize model
model = FakeNewsClassifier().to(DEVICE)
optimizer = AdamW(model.parameters(), lr=LR)
criterion = torch.nn.CrossEntropyLoss()

# Training loop
total_training_start = time.time()

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []

    print(f"\n🔁 Epoch {epoch+1}/{EPOCHS}")
    epoch_start = time.time()

    for batch in tqdm(train_loader, desc="Training", leave=False):
        batch_start = time.time()

        input_ids = batch['input_ids'].to(DEVICE)
        attention_mask = batch['attention_mask'].to(DEVICE)
        labels = batch['labels'].to(DEVICE)

        optimizer.zero_grad()
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        preds = torch.argmax(outputs, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

        batch_time = time.time() - batch_start
        tqdm.write(f"🕒 Batch time: {batch_time:.2f}s | Loss: {loss.item():.4f}")

    acc = accuracy_score(all_labels, all_preds)
    epoch_time = time.time() - epoch_start
    print(f"✅ Epoch {epoch+1} complete | Loss: {total_loss:.4f} | Accuracy: {acc:.4f} | Time: {epoch_time:.2f}s")

total_training_time = time.time() - total_training_start
print(f"\n🏁 Training complete in {total_training_time:.2f}s")

# Save model
torch.save(model.state_dict(), "models/bert_fakenews.pt")
print("💾 Model saved to models/bert_fakenews.pt")