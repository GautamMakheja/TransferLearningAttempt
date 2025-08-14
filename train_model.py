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
import json # New import for JSON

LEARNING_RATE = 4.635045462144991e-05
WEIGHT_DECAY = 0.00010376598271969767
DATASET_SIZE = 500
EPOCHS = 50
ACTIVATION_FUN = "swish"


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

# --- NEW: Filter statements with a maximum length of 500 characters ---
original_rows = len(df)
print(f"{original_rows} many rows originally")
df = df[df['statement'].str.len() <= 500]
print(f"Filtered out {original_rows - len(df)} statements longer than 500 characters.")
print(f"Remaining dataset size: {len(df)} rows.")

df.dropna(subset=['statement', 'verdict'], inplace=True)
print(f"Remaining dataset size: {len(df)} rows.")

# --- NEW DEBUGGING CHECK ---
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

# --- NEW: Print the label vectors for debugging ---
print("\n--- NEW DEBUGGING: Label Vectors ---")
print("Mapping from text label to integer ID:")
print(label_to_id)
print("\nMapping from integer ID back to text label:")
print(id_to_label)
print("\nFirst 5 rows of DataFrame with new 'label_id' column:")
print(df[['verdict', 'label_id']].head())
print("------------------------------------")

# --- NEW: Calculate and print class distribution to check for imbalance ---
print("\nClass distribution:")
print(df['verdict'].value_counts())

# Split the data into training and validation sets
# `stratify=df['label_id']` ensures the train/val sets have the same label distribution.
train_df, val_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label_id'])

# --- 2. Tokenizer and Dataset Setup ---
print("\n--- Step 2: Setting up Tokenizer and Datasets ---")

tokenizer = XLNetTokenizer.from_pretrained('xlnet-base-cased')
max_length = 128 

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

train_dataset = TextDataset(train_df, tokenizer, max_length)
val_dataset = TextDataset(val_df, tokenizer, max_length)

batch_size = 32
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size)

# --- 3. Model, Optimizer, and Device Setup ---
print("\n--- Step 3: Initializing Model and Optimizer ---")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

model = XLNetForSequenceClassification.from_pretrained(
    'xlnet-base-cased',
    num_labels=num_labels,
    output_attentions=False,
    output_hidden_states=True,
)

config = model.config
config.ff_activation = ACTIVATION_FUN

# Set dropout manually after model creation
for layer in model.transformer.layer:
    layer.rel_attn.dropout.p = 0.1
    layer.ff.dropout.p = 0.1

model.to(device)

optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)  

# --- NEW: Implement weighted loss function to handle class imbalance ---
class_counts = df['label_id'].value_counts().sort_index().values
class_weights = 1.0 / class_counts
class_weights = torch.FloatTensor(class_weights).to(device)
loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights)


# 1. Trying out Dynamic Learning Rate with a Scheduler - A fixed learning rate isn't always optimal. A learning rate scheduler adjusts the learning rate throughout training. For instance, it can start with a high learning rate to learn quickly and then gradually decrease it as the model gets closer to an optimal solution, allowing for more precise adjustments.
# Total number of training steps
total_steps = len(train_loader) * EPOCHS

scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=0,
    num_training_steps=total_steps
)

# --- 4. Training and Evaluation Functions ---
print("\n--- Step 4: Defining Training and Evaluation Functions ---")

def train_epoch(model, data_loader, optimizer, device, loss_fn):
    """
    Trains the model for one epoch.
    """
    model.train()
    total_loss = 0
    for batch in data_loader:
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
    
    return total_loss / len(data_loader)

def evaluate(model, data_loader, device, loss_fn):
    """
    Evaluates the model on a given data loader and returns accuracy, loss,
    true labels, and predictions.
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
    
    return accuracy, avg_loss, true_labels, predictions

# --- 5. Training Loop ---
print("\n--- Step 5: Starting Training Loop ---")

# --- NEW: Initialize history dictionary ---
history = {
    'train_loss': [],
    'train_accuracy': [],
    'val_loss': [],
    'val_accuracy': [],
}

# --- NEW: Start time tracking ---
start = time.time()
print(f"Training started at: {time.ctime(start)}")

epochs = EPOCHS

for epoch in range(epochs):
    start_time = time.time()
    print(f"Epoch {epoch + 1}/{epochs}")
    train_loss = train_epoch(model, train_loader, optimizer, device, loss_fn)
    
    train_accuracy, _, _, _ = evaluate(model, train_loader, device, loss_fn)
    val_accuracy, val_loss, val_true, val_preds = evaluate(model, val_loader, device, loss_fn)

    # NEW: Append to history dictionary
    history['train_loss'].append(train_loss)
    history['train_accuracy'].append(train_accuracy)
    history['val_loss'].append(val_loss)
    history['val_accuracy'].append(val_accuracy)

    print(f"  Training Loss: {train_loss:.4f}, Training Accuracy: {train_accuracy:.4f}")
    print(f"  Validation Loss: {val_loss:.4f}, Validation Accuracy: {val_accuracy:.4f}")
    end_time = time.time()
    total_duration = end_time - start_time
    print(f"Time taken to train this epoch was {total_duration:.4f}")

# --- End time tracking and duration calculation ---
end = time.time()
total_duration = end - start
print(f"\nTraining finished at: {time.ctime(end)}")
print(f"Total training time: {total_duration:.2f} seconds")
# -------------------------------------- ---

# --- Step 6: Saving the Model and History ---
print("\n--- Step 6: Saving the Trained Model and History ---")
output_dir = r"TrainedModel\outputData"

# Define the paths for the saved files
history_path = r'TrainedModel\history\history.json'
true_labels_path = r"TrainedModel\TrueLabels\true_labels.npy"
predictions_path = r"TrainedModel\PredictionsPath\predictions.npy"


# Save the history to a JSON file
with open(history_path, 'w') as f:
    json.dump(history, f, indent=4)
print(f"Training history saved to '{history_path}'.")

# Save true labels and predictions for visualization
np.save(true_labels_path, np.array(val_true))
np.save(predictions_path, np.array(val_preds))
print(f"Final true labels and predictions saved.")

# Save the model's state_dict and the label mappings
torch.save(model.state_dict(), os.path.join(output_dir, 'xlnet_model.pth'))
torch.save(label_to_id, os.path.join(output_dir, 'label_to_id.pth'))
torch.save(id_to_label, os.path.join(output_dir, 'id_to_label.pth'))
print(f"Model saved to '{output_dir}'.")

print("\n--- Step 7: Training Complete! ---")