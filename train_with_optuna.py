import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import XLNetTokenizer, XLNetForSequenceClassification, XLNetConfig, get_linear_schedule_with_warmup
from torch.optim import AdamW
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import os
import numpy as np
import time
import optuna

# --- NEW: Optuna Study Settings ---
N_TRIALS = 20  # Number of hyperparameter combinations to try
EPOCHS_PER_TRIAL = 5
PATIENCE = 3  # Number of epochs to wait for improvement before stopping
MIN_DELTA = 0.001  # Minimum change in validation loss to be considered an improvement
# Constants
DATASET_SIZE = 1000
# Best Hyperparameters (results from optuna):
# max_length: 74
# warmup_steps: 0
# learning_rate: 4.635045462144991e-05
# weight_decay: 0.00010376598271969767
# dropout: 0.1
# use ff_activation = swish 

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

df = df.head(DATASET_SIZE)

# Map string labels to integers
labels = df['verdict'].unique()
label_to_id = {label: i for i, label in enumerate(labels)}
df['label_id'] = df['verdict'].map(label_to_id)
num_labels = len(labels)

# Split the data into training and validation sets
train_df, val_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label_id'])

print(f"Found {num_labels} unique labels: {labels}")
print("\nClass distribution:")
print(df['verdict'].value_counts())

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

# --- 4. The main Optuna objective function ---
def objective(trial):
    """
    Defines the objective function for Optuna to minimize.
    """
    # --- Step 4.1: Suggest hyperparameters for this trial ---
    # These are the best hyperparameters you found previously, fixed for this run
    learning_rate = 4.635045462144991e-05
    weight_decay = 0.00010376598271969767
    dropout = 0.1
    # NEW: Suggest ff_activation
    ff_activation = trial.suggest_categorical("ff_activation", ["gelu", "relu", "swish"])

    print(f"\n--- Starting Trial {trial.number + 1}/{N_TRIALS} ---")
    print(f"  Suggested Hyperparameters: ff_activation={ff_activation}")

    # --- Step 4.2: Initialize model with suggested hyperparameters ---
    config = XLNetConfig.from_pretrained(
        'xlnet-base-cased',
        num_labels=num_labels
    )
    config.hidden_dropout_prob = dropout
    config.attention_probs_dropout_prob = dropout
    # NEW: Apply suggested ff_activation
    config.ff_activation = ff_activation
    
    # The previous error was because the model's architecture was being changed.
    # To fix this, we need to ensure the base model configuration is used,
    # and we only modify the parameters that can be changed without a size mismatch.
    # `ff_activation` can be changed without causing a size mismatch.
    model = XLNetForSequenceClassification.from_pretrained(
        'xlnet-base-cased',
        config=config
    )
    model.to(device)

    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    
    class_counts = df['label_id'].value_counts().sort_index().values
    class_weights = 1.0 / class_counts
    class_weights = torch.FloatTensor(class_weights).to(device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights)

    # Total number of training steps
    total_steps = len(train_loader) * EPOCHS_PER_TRIAL

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=0,
        num_training_steps=total_steps
    )
    
    # --- Step 4.3: Train and evaluate with the suggested hyperparameters ---
    validation_accuracy = train_and_evaluate(model, train_loader, val_loader, loss_fn, optimizer, scheduler, EPOCHS_PER_TRIAL, device)
    
    # --- Step 4.4: Return the metric Optuna should optimize ---
    print(f"  Trial {trial.number + 1} finished with validation accuracy: {validation_accuracy:.4f}")
    return validation_accuracy

# --- 5. Run the Optuna study ---
if __name__ == "__main__":
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=N_TRIALS)

    print("\n--- Hyperparameter Tuning Complete ---")
    print(f"Number of finished trials: {len(study.trials)}")
    print("Best trial:")
    trial = study.best_trial

    print(f"  Validation Accuracy: {trial.value:.4f}")
    print("  Best Hyperparameters:")
    for key, value in trial.params.items():
        print(f"    {key}: {value}")