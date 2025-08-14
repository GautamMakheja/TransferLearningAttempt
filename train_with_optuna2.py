import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import XLNetTokenizer, XLNetForSequenceClassification
from transformers import XLNetConfig, XLNetForSequenceClassification
from transformers import get_linear_schedule_with_warmup
from torch.optim import AdamW
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import os
import numpy as np
import time

# --- Optuna Study Settings (These values are now hardcoded) ---
# The best hyperparameters found by the previous Optuna run are now used directly.
LEARNING_RATE = 4.635045462144991e-05
WEIGHT_DECAY = 0.00010376598271969767
DROPOUT = 0.1
BATCH_SIZE = 32 # Assuming a good value from the search space
MAX_LENGTH = 128 # Assuming a good value from the search space
WARMUP_STEPS = 0 # Assuming a good value from the search space
EPOCHS = 10 # Increase this for final training, as early stopping will manage it.

# Early Stopping Parameters
PATIENCE = 3 # Number of epochs to wait for improvement before stopping
MIN_DELTA = 0.001 # Minimum change in validation loss to be considered an improvement

DATASET_SIZE = 5000

print("--- Step 1: Loading and Preprocessing Data ---")

file_path = "limiteddataset.csv"
if not os.path.exists(file_path):
    print(f"Error: The file '{file_path}' was not found.")
    exit()

try:
    df = pd.read_csv(file_path)
except Exception as e:
    print(f"Error reading CSV file: {e}")
    exit()

print(df.head())

# Filter statements with a maximum length of 500 characters
original_rows = len(df)
print(f"{original_rows} many rows originally")
df = df[df['statement'].str.len() <= 500]
print(f"Filtered out {original_rows - len(df)} statements longer than 500 characters.")
print(f"Remaining dataset size: {len(df)} rows.")

df.dropna(subset=['statement', 'verdict'], inplace=True)
print(f"Remaining dataset size: {len(df)} rows.")

print("--- Data Loaded Successfully ---")
print("Columns in DataFrame:", df.columns.tolist())
print("\nFirst 5 rows of the DataFrame:")
print(df.head())
print("---------------------------------")
if df.empty:
    print("\nError: The DataFrame is empty after loading the CSV. Please check if your file has data.")
    exit()

df = df.head(DATASET_SIZE)

# Map string labels to integers
labels = df['verdict'].unique()
label_to_id = {label: i for i, label in enumerate(labels)}
id_to_label = {i: label for i, label in enumerate(labels)}
df['label_id'] = df['verdict'].map(label_to_id)
num_labels = len(labels)

print(f"Found {num_labels} unique labels: {labels}")

print("\n--- NEW DEBUGGING: Label Vectors ---")
print("Mapping from text label to integer ID:")
print(label_to_id)
print("\nMapping from integer ID back to text label:")
print(id_to_label)
print("\nFirst 5 rows of DataFrame with new 'label_id' column:")
print(df[['verdict', 'label_id']].head())
print("------------------------------------")

print("\nClass distribution:")
print(df['verdict'].value_counts())

# Split the data into training and validation sets
train_df, val_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label_id'])

# --- 2. Tokenizer and Dataset Setup ---
print("\n--- Step 2: Setting up Tokenizer and Datasets ---")

class TextDataset(Dataset):
    """
    A custom PyTorch Dataset to handle our text data.
    """
    def __init__(self, dataframe, tokenizer, max_length):
        self.tokenizer = tokenizer
        self.data = dataframe
        self.max_length = max_length

    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        text = self.data.iloc[idx]['statement']
        label = self.data.iloc[idx]['label_id']

        encoding = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

tokenizer = XLNetTokenizer.from_pretrained('xlnet-base-cased')
train_dataset = TextDataset(train_df, tokenizer, MAX_LENGTH)
val_dataset = TextDataset(val_df, tokenizer, MAX_LENGTH)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)


# --- 3. Model, Optimizer, and Device Setup ---
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"\nUsing device: {device}")

def train_and_evaluate(model, train_loader, val_loader, loss_fn, optimizer, scheduler, epochs, device):
    """
    A helper function to train and evaluate the model, now with Early Stopping.
    """
    best_val_loss = float('inf')
    epochs_no_improve = 0
    best_accuracy = 0.0

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for batch in train_loader:
            optimizer.zero_grad()
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            outputs = model(input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            
            loss = loss_fn(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()
        
        val_accuracy, val_loss = evaluate(model, val_loader, device, loss_fn)

        # Early Stopping Logic
        if val_loss < best_val_loss - MIN_DELTA:
            best_val_loss = val_loss
            epochs_no_improve = 0
            best_accuracy = val_accuracy
        else:
            epochs_no_improve += 1
        
        print(f"Epoch {epoch + 1}/{epochs}: Validation Loss: {val_loss:.4f}, Validation Accuracy: {val_accuracy:.4f}")
        if epochs_no_improve >= PATIENCE:
            print(f"  Early stopping triggered! Training stopped after {epoch + 1} epochs.")
            break
            
    return best_accuracy

def evaluate(model, data_loader, device, loss_fn):
    """
    Evaluates the model on a given data loader and returns accuracy and loss.
    """
    model.eval()
    total_loss = 0
    predictions = []
    true_labels = []

    with torch.no_grad():
        for batch in data_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            outputs = model(input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            
            loss = loss_fn(logits, labels)
            
            total_loss += loss.item()
            _, preds = torch.max(logits, dim=1)

            predictions.extend(preds.cpu().numpy())
            true_labels.extend(labels.cpu().numpy())
    
    avg_loss = total_loss / len(data_loader)
    accuracy = accuracy_score(true_labels, predictions)
    
    return accuracy, avg_loss


# --- Main training loop using optimized hyperparameters ---
if __name__ == "__main__":
    print("\n--- Step 4: Initializing Model with Optimized Hyperparameters ---")
    config = XLNetConfig.from_pretrained(
        'xlnet-base-cased',
        num_labels=num_labels
    )
    config.hidden_dropout_prob = DROPOUT
    config.attention_probs_dropout_prob = DROPOUT
    
    model = XLNetForSequenceClassification.from_pretrained(
        'xlnet-base-cased',
        config=config
    )
    model.to(device)

    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    
    class_counts = df['label_id'].value_counts().sort_index().values
    class_weights = 1.0 / class_counts
    class_weights = torch.FloatTensor(class_weights).to(device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights)

    total_steps = len(train_loader) * EPOCHS

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=WARMUP_STEPS,
        num_training_steps=total_steps
    )
    
    print("\n--- Step 5: Starting Final Training with Optimized Hyperparameters ---")
    best_accuracy = train_and_evaluate(model, train_loader, val_loader, loss_fn, optimizer, scheduler, EPOCHS, device)
    print(f"\nTraining Complete! Best validation accuracy: {best_accuracy:.4f}")

    # --- Step 6: Saving the model for later use ---
    output_dir = "./model_save"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    model_path = os.path.join(output_dir, "xlnet_model.pth")
    torch.save(model.state_dict(), model_path)
    print(f"\nModel saved to '{model_path}'")

    # Also save the label mappings
    torch.save(label_to_id, os.path.join(output_dir, "label_to_id.pth"))
    torch.save(id_to_label, os.path.join(output_dir, "id_to_label.pth"))
    print("Label mappings saved.")