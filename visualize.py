import json
import torch
import matplotlib.pyplot as plt
import os
import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

print("--- Step 1: Loading Training History ---")

# Define the base directory for model-related files
model_save_dir = "TrainedModel"

# Use os.path.join() to create cross-platform compatible paths
history_path = os.path.join(model_save_dir, "history", "history.json")
true_labels_path = os.path.join(model_save_dir, "TrueLabels", "true_labels.npy")
predictions_path = os.path.join(model_save_dir, "PredictionsPath", "predictions.npy")
label_map_path = os.path.join(model_save_dir, "outputData", "id_to_label.pth")

if not os.path.exists(history_path):
    print(f"Error: The file '{history_path}' was not found. Please run the training script first.")
    exit()
if not os.path.exists(true_labels_path) or not os.path.exists(predictions_path):
    print("Error: True labels or predictions files were not found. Please run the training script.")
    exit()
if not os.path.exists(label_map_path):
    print("Error: Label mapping file was not found.")
    exit()

try:
    # Load history data
    with open(history_path, 'r') as f:
        history = json.load(f)
    
    # Load true labels and predictions
    val_true_labels = np.load(true_labels_path)
    val_predictions = np.load(predictions_path)
    
    # Load label mapping with the new `weights_only=False` argument
    # This is necessary because the saved file contains a Python dictionary object,
    # not just model weights. This is safe to do since you created the file yourself.
    id_to_label = torch.load(label_map_path, weights_only=False)
    class_labels = [id_to_label[i] for i in range(len(id_to_label))]

except Exception as e:
    print(f"Error reading required files: {e}")
    exit()

print("Training history loaded successfully.")

# --- Step 2: Visualizing Loss and Accuracy ---
print("\n--- Step 2: Creating and Saving Visualizations ---")
# Use os.path.join for the output directory as well
output_dir = os.path.join('.', 'visualizations')
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

epochs = range(1, len(history['train_loss']) + 1)

# Create a figure with three subplots: Loss, Accuracy, and Confusion Matrix
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(25, 8))

# Plot 1: Training and Validation Loss
ax1.plot(epochs, history['train_loss'], label='Training Loss')
ax1.plot(epochs, history['val_loss'], label='Validation Loss')
ax1.set_title('Training and Validation Loss', fontsize=16)
ax1.set_xlabel('Epochs', fontsize=12)
ax1.set_ylabel('Loss', fontsize=12)
ax1.legend()
ax1.grid(True)

# Plot 2: Training and Validation Accuracy
ax2.plot(epochs, history['train_accuracy'], label='Training Accuracy')
ax2.plot(epochs, history['val_accuracy'], label='Validation Accuracy')
ax2.set_title('Training and Validation Accuracy', fontsize=16)
ax2.set_xlabel('Epochs', fontsize=12)
ax2.set_ylabel('Accuracy', fontsize=12)
ax2.legend()
ax2.grid(True)

# Plot 3: Confusion Matrix
cm = confusion_matrix(val_true_labels, val_predictions)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_labels)
disp.plot(cmap=plt.cm.Blues, ax=ax3)
ax3.set_title('Confusion Matrix', fontsize=16)
ax3.set_xlabel('Predicted Label', fontsize=12)
ax3.set_ylabel('True Label', fontsize=12)

# Adjust layout to prevent titles from overlapping
plt.tight_layout()

save_path = os.path.join(output_dir, 'training_performance.png')
plt.savefig(save_path)
print(f"Visualization saved to '{save_path}'.")
plt.show()

# The visualization script now correctly plots the training history that is being saved in a JSON file
