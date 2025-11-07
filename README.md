# Credit Card Fraud Detection

A machine learning project for detecting credit card fraud using Neural Networks (MLP/Perceptron) and Logistic Regression. This project implements various deep learning models with different regularization techniques and evaluates their performance on the Credit Card Fraud Detection dataset.

This project was developed collaboratively by Fatemeh Jelambadani and Mahdi Ghafari Farid.
## Table of Contents

- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Features](#features)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Models Implemented](#models-implemented)
- [Results](#results)
- [Requirements](#requirements)
- [License](#license)

## Project Overview

This project aims to detect fraudulent credit card transactions using machine learning techniques. The dataset is highly imbalanced, with fraudulent transactions representing only a small fraction of the total transactions. We use various techniques including:

- Data preprocessing and normalization
- SMOTE-Tomek for handling class imbalance
- Neural Networks (MLP) with different configurations
- Logistic Regression
- Comprehensive model evaluation metrics

## Dataset

The project uses the [Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) from Kaggle.

### Dataset Information:
- **Total Transactions**: 284,807
- **Features**: 30 (V1-V28 are PCA transformed features, Time, and Amount)
- **Target**: Class (0 = Normal, 1 = Fraud)
- **Class Distribution**: Highly imbalanced (fraud cases: ~0.17%)

### Download the Dataset:

1. Download the dataset from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
2. Place the `creditcard.csv` file in the `data/` directory
3. If the `data/` directory doesn't exist, create it:
   ```bash
   mkdir data
   ```

##  Features

- **Data Preprocessing**: StandardScaler for feature normalization
- **Handling Imbalance**: SMOTE-Tomek combination technique
- **Multiple Models**: 
  - Single-layer Perceptron
  - Single-layer Perceptron with Dropout
  - Single-layer Perceptron with L2 Regularization
  - Single-layer Perceptron with Dropout + L2 Regularization
  - Two-layer Neural Network with Dropout + L2 Regularization
  - Logistic Regression
- **Comprehensive Evaluation**: 
  - Precision, Recall, F1-Score
  - Confusion Matrix
  - ROC Curve and AUC Score
  - Training curves (Accuracy and Loss)

##  Installation

### Prerequisites

- Python 3.8 or higher
- pip or conda

### Steps

1. **Clone the repository**:
   ```bash
   git clone <your-repo-url>
   cd credit-card-fraud-detection
   ```

2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Download and place the dataset**:
   - Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
   - Create a `data` directory and place the file there:
     ```bash
     mkdir data
     # Place creditcard.csv in the data/ directory
     ```

##  Usage

### Running the Notebook

1. **Start Jupyter Notebook**:
   ```bash
   jupyter notebook
   ```

2. **Open the notebook**:
   - Open `Q1_final_answer.ipynb`

3. **Run all cells**:
   - Make sure the dataset is in the `data/` directory
   - The notebook will automatically load the dataset and train the models

### Running as Python Script

If you prefer to run as a script, you can convert the notebook to a Python script:

```bash
jupyter nbconvert --to script Credit_Card_Fraud_Detection.ipynb
python Credit_Card_Fraud_Detection.py
```

##  Project Structure

```
Credit_Card_Fraud_Detection/
│
├── data/                       # Dataset directory (tracked empty; contents ignored)
│   ├── .gitkeep                # Keeps the folder in git
│   └── creditcard.csv          # Place the dataset here (not committed)
│
├── Credit_Card_Fraud_Detection.ipynb  # Main notebook with all experiments
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation
├── .gitignore                  # Git ignore file
└── LICENSE                     # MIT License
```

## 🤖 Models Implemented

### 1. Single-Layer Perceptron
- Architecture: Dense(64) → Dense(1)
- Activation: ReLU → Sigmoid
- Optimizer: Adam (lr=0.0001)
- Loss: Binary Crossentropy

### 2. Single-Layer Perceptron with Dropout
- Same as above with Dropout(0.3) after first layer
- Prevents overfitting

### 3. Single-Layer Perceptron with L2 Regularization
- Same as model 1 with L2 regularization (λ=0.0001)
- Reduces overfitting through weight penalty

### 4. Single-Layer Perceptron with Dropout + L2 Regularization
- Combines both techniques for better generalization

### 5. Two-Layer Neural Network
- Architecture: Dense(128) → Dropout(0.2) → Dense(64) → Dropout(0.2) → Dense(1)
- L2 regularization on both dense layers
- More complex model for better feature learning

### 6. Logistic Regression
- Baseline model for comparison
- Simple linear classifier

## 📈 Results

The project evaluates all models using multiple metrics:

- **Precision**: Measures the accuracy of positive predictions
- **Recall**: Measures the ability to find all positive samples
- **F1-Score**: Harmonic mean of precision and recall
- **AUC-ROC**: Area under the ROC curve

### Expected Performance:
- Two-layer Neural Network typically achieves the best F1-Score (~0.75)
- All models show good recall (ability to detect fraud)
- Precision varies based on model complexity and regularization

## 📦 Requirements

See `requirements.txt` for the complete list of dependencies. Main packages include:

- `pandas`: Data manipulation and analysis
- `numpy`: Numerical computing
- `matplotlib`: Plotting and visualization
- `seaborn`: Statistical visualization
- `scikit-learn`: Machine learning utilities
- `tensorflow`: Deep learning framework
- `imbalanced-learn`: Handling imbalanced datasets

## 🔧 Configuration

Key hyperparameters in the notebook:

- **Test Size**: 30% of the data
- **Random State**: 42 (for reproducibility)
- **Epochs**: 40
- **Batch Size**: 32
- **Learning Rate**: 0.0001
- **SMOTE-Tomek Ratio**: 0.5 (50% of minority class)

## 📝 Notes

- The dataset is highly imbalanced, so SMOTE-Tomek is crucial for training
- All features (except Class) are normalized using StandardScaler
- Models are trained on resampled data but evaluated on original test set
- The project uses stratified splitting to maintain class distribution

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

## 🙏 Acknowledgments

- Dataset provided by [Machine Learning Group - ULB](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- Built with TensorFlow, scikit-learn, and other open-source libraries

## 📧 Contact

For questions or suggestions, please open an issue in the repository.

