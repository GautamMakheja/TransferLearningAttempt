import pandas as pd
import torch
from transformers import XLNetTokenizer, XLNetForSequenceClassification
from sklearn.metrics import accuracy_score
import os

# Step 1: Load the data properly
file_path = "veritas_dataset.csv"
if not os.path.exists(file_path):
    print(f"Error: The file '{file_path}' was not found.")
    exit()

try:
    df = pd.read_csv(file_path)
except Exception as e:
    print(f"Error reading CSV file: {e}")
    exit()

# Limit the dataset size for faster training
df = df.tail(200)


print("--- Step 1: Setting up Model and Tokenizer ---")

# --- FIX: Using os.path.join for platform-independent paths ---
output_dir = os.path.join('TrainedModel', 'outputData')
model_path = os.path.join(output_dir, 'xlnet_model.pth')
label_to_id_path = os.path.join(output_dir, 'label_to_id.pth')
# --- FIX: Correcting the path for id_to_label ---
id_to_label_path = os.path.join(output_dir, 'id_to_label.pth')

if not os.path.exists(model_path):
    print(f"Error: The file '{model_path}' was not found. Please train and save the model first.")
    exit()

# Load the label mappings to know the number of labels
try:
    label_to_id = torch.load(TrainedModel\outputData\label_to_id.pth)
    id_to_label = torch.load(TrainedModel\outputData\id_to_label.pth)
except Exception as e:
    print(f"Error loading label mappings: {e}")
    exit()

num_labels = len(id_to_label)
print(f"Loaded label mappings with {num_labels} labels.")

# Load the same tokenizer
tokenizer = XLNetTokenizer.from_pretrained('xlnet-base-cased')
max_length = 128
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# --- Step 2: Load the Saved Model ---
print("\n--- Step 2: Loading the Trained Model ---")

# Initialize the model architecture
model = XLNetForSequenceClassification.from_pretrained(
    'xlnet-base-cased',
    num_labels=num_labels,
)
model.to(device)

# Load the saved state dictionary
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval() # Set the model to evaluation mode

print("Model loaded successfully and set to evaluation mode.")

# --- Step 3: Test on a Smaller, New Dataset ---
print("\n--- Step 3: Preparing a New Dataset for Testing ---")

# --- MODIFICATION: Added a 'verdict' column for accuracy calculation ---
test_data = {
    'statement': [
        "The sun is a star.",
        "The Earth is flat.",
        "My dog can speak.",
        "Water boils at 100 degrees Celsius at sea level.",
        "Birds are not dinosaurs.",
    ],
    'verdict': [
        'False',  # Assuming 'False' for factual statements
        'True',   # Assuming 'True' for false statements
        'True',   # Assuming 'True' for false statements
        'False',  # Assuming 'False' for factual statements
        'True',   # Assuming 'True' for false statements
    ]
}
test_df = pd.DataFrame(test_data)
test_df['label_id'] = test_df['verdict'].map(label_to_id)

print("Test dataset created:")
print(test_df)

# --- Step 4: Making Predictions and Calculating Accuracy ---
print("\n--- Step 4: Making Predictions on New Data ---")

def predict_single_text(text, model, tokenizer, device, id_to_label):
    """
    A helper function to make a prediction on a single string of text.
    """
    encoding = tokenizer.encode_plus(
        text,
        add_special_tokens=True,
        max_length=max_length,
        padding='max_length',
        truncation=True,
        return_attention_mask=True,
        return_tensors='pt'
    )
    
    input_ids = encoding['input_ids'].to(device)
    attention_mask = encoding['attention_mask'].to(device)
    
    with torch.no_grad():
        outputs = model(input_ids, attention_mask=attention_mask)
        logits = outputs.logits
        _, prediction = torch.max(logits, dim=1)
    
    predicted_label_id = prediction.item()
    predicted_label = id_to_label[predicted_label_id]
    
    return predicted_label

# Loop through the new DataFrame and predict
test_df['predicted_verdict'] = test_df['statement'].apply(
    lambda x: predict_single_text(x, model, tokenizer, device, id_to_label)
)

print("Predictions complete:")
print(test_df)

# --- NEW: Calculate and print the final accuracy ---
print("\n--- Step 5: Calculating Accuracy ---")
true_labels = test_df['label_id']
predicted_labels = test_df['predicted_verdict'].map(label_to_id)
accuracy = accuracy_score(true_labels, predicted_labels)
print(f"Accuracy on the new test data: {accuracy:.2f}")
