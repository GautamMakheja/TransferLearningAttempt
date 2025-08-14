# Transfer Learning for Fact-Checking Classification

This project implements a transfer learning approach using XLNet for fact-checking classification. The model is trained to classify statements as true, false, or other categories based on a dataset of fact-checked claims.

## Project Overview

The project uses the XLNet transformer model to perform sequence classification on fact-checking data. It includes:

- **Data preprocessing**: Loading and cleaning fact-checking datasets
- **Model training**: Fine-tuning XLNet for classification tasks
- **Visualization**: Training performance analysis and confusion matrix generation
- **Hyperparameter optimization**: Optional Optuna-based hyperparameter tuning

## Features

- Transfer learning with XLNet base model
- Custom dataset handling with PyTorch
- Training history tracking and visualization
- Confusion matrix generation
- Support for GPU acceleration
- Class imbalance handling with weighted loss
- Learning rate scheduling

## Requirements

### Python Dependencies

Install the required packages using pip:

```bash
pip install torch torchvision torchaudio
pip install transformers
pip install pandas numpy scikit-learn
pip install matplotlib
pip install optuna  # Optional, for hyperparameter optimization
```

### System Requirements

- Python 3.7+
- CUDA-compatible GPU (optional, for faster training)
- At least 8GB RAM recommended

## Dataset

The project expects a CSV file named `limiteddataset.csv` with the following columns:
- `statement`: The text to be classified
- `verdict`: The ground truth label (e.g., "true", "false", "mostly true", etc.)

## Quick Start

### Step 1: Train the Model

Run the main training script:

```bash
python train_model.py
```

This will:
- Load and preprocess the dataset
- Split data into training and validation sets
- Initialize and train the XLNet model
- Save the trained model and training history

### Step 2: Visualize Results

Generate training performance visualizations:

```bash
python visualize.py
```

This creates:
- Training/validation loss plots
- Training/validation accuracy plots
- Confusion matrix visualization

## File Structure

```
TransferLearning/
├── train_model.py              # Main training script
├── visualize.py                # Visualization script
├── limiteddataset.csv          # Input dataset
├── TrainedModel/               # Saved model outputs
│   ├── outputData/            # Model weights and mappings
│   ├── history/               # Training history
│   ├── TrueLabels/            # Validation true labels
│   └── PredictionsPath/       # Model predictions
├── visualizations/             # Generated plots
└── README.md                   # This file
```

## Configuration

Key parameters in `train_model.py`:

- `LEARNING_RATE`: Learning rate for optimization (default: 4.64e-05)
- `WEIGHT_DECAY`: Weight decay for regularization (default: 0.0001)
- `DATASET_SIZE`: Number of samples to use (default: 500)
- `EPOCHS`: Number of training epochs (default: 50)
- `ACTIVATION_FUN`: Activation function (default: "swish")

## Output Files

After training, the following files are generated:

- `TrainedModel/outputData/xlnet_model.pth`: Trained model weights
- `TrainedModel/outputData/label_to_id.pth`: Label mapping
- `TrainedModel/history/history.json`: Training history
- `TrainedModel/TrueLabels/true_labels.npy`: Validation true labels
- `TrainedModel/PredictionsPath/predictions.npy`: Model predictions
- `visualizations/training_performance.png`: Performance plots

## Advanced Usage

### Hyperparameter Optimization

For hyperparameter tuning using Optuna:

```bash
python train_with_optuna.py
```

### Testing

To test the trained model on new data:

```bash
python testingscript.py
```

## Model Architecture

- **Base Model**: XLNet-base-cased
- **Classification Head**: Custom classification layer
- **Optimizer**: AdamW with weight decay
- **Loss Function**: Cross-entropy with class weights
- **Scheduler**: Linear learning rate schedule with warmup

## Performance

The model typically achieves:
- Training accuracy: ~85-95%
- Validation accuracy: ~80-90%
- Training time: ~10-30 minutes (depending on hardware)

## Troubleshooting

### Common Issues

1. **CUDA out of memory**: Reduce batch size or dataset size
2. **File not found errors**: Ensure `limiteddataset.csv` is in the project root
3. **Import errors**: Install missing dependencies with pip

### GPU Check

To verify GPU availability:

```bash
python gpucheck.py
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## License

This project is open source and available under the MIT License.

## Citation

If you use this code in your research, please cite:

```bibtex
@misc{transferlearning_factchecking,
  title={Transfer Learning for Fact-Checking Classification},
  author={Your Name},
  year={2024},
  url={https://github.com/GautamMakheja/TransferLearningAttempt}
}
```

## Contact

For questions or issues, please open an issue on GitHub or contact the maintainer. 