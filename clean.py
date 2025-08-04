import pandas as pd
from sklearn.model_selection import train_test_split
import re

# Load datasets
true_df = pd.read_csv("data/True.csv")
fake_df = pd.read_csv("data/Fake.csv")

# Add labels
true_df['label'] = 0
fake_df['label'] = 1

# Combine datasets
df = pd.concat([true_df, fake_df], ignore_index=True)

# Optional: Combine title and text
df['content'] = df['title'] + " " + df['text']

# Optional: Clean text
def clean_text(text):
    text = re.sub(r"http\S+", "", text)  # remove URLs
    text = re.sub(r"[^A-Za-z0-9(),!?\'\`]", " ", text)  # remove special chars
    text = re.sub(r"\s{2,}", " ", text)  # remove extra spaces
    return text.strip().lower()

df['content'] = df['content'].apply(clean_text)

# Shuffle and split
df = df.sample(frac=1).reset_index(drop=True)
train_texts, test_texts, train_labels, test_labels = train_test_split(
    df['content'], df['label'], test_size=0.2, random_state=42
)

# Save splits (optional)
train_df = pd.DataFrame({'text': train_texts, 'label': train_labels})
test_df = pd.DataFrame({'text': test_texts, 'label': test_labels})
train_df.to_csv("data/train.csv", index=False)
test_df.to_csv("data/test.csv", index=False)
