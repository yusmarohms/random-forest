# Random Forest Classification for Breast Cancer Diagnosis

## Project Overview

This project implements a Machine Learning classification model using the Random Forest algorithm to classify breast cancer tumors into two categories: **Benign** and **Malignant**.

The project uses the Breast Cancer Wisconsin (Diagnostic) dataset provided by Scikit-learn. It demonstrates a basic supervised learning workflow, including data preparation, model training, prediction, evaluation, and visualization.

This project was developed as part of an academic Machine Learning assignment.

## Dataset

The dataset is loaded directly from Scikit-learn using `load_breast_cancer()`.

- **Dataset Name:** Breast Cancer Wisconsin (Diagnostic)
- **Source:** Scikit-learn
- **Number of Features:** 30
- **Classification:** Binary Classification
- **Target Classes:**
  - 0: Benign
  - 1: Malignant

## Technologies Used

- Python
- Pandas
- Matplotlib
- Scikit-learn

## Methodology

The project follows these steps:

1. **Data Loading**  
   Load the Breast Cancer Wisconsin dataset using Scikit-learn.

2. **Data Preparation**  
   Prepare the feature variables and transform the target labels into binary classification values.

3. **Data Splitting**  
   Divide the dataset into training data (80%) and testing data (20%) using `train_test_split`.

4. **Model Training**  
   Train a Random Forest classifier using Scikit-learn.

5. **Prediction**  
   Use the trained model to predict tumor classifications from the testing dataset.

6. **Model Evaluation**  
   Evaluate the model using several classification metrics.

7. **Visualization**  
   Display the class distribution and confusion matrix.

## Model Configuration

The Random Forest model uses the following parameters:

| Parameter | Value |
|---|---|
| n_estimators | 200 |
| max_depth | 5 |
| min_samples_split | 4 |
| min_samples_leaf | 2 |
| class_weight | balanced |
| random_state | 42 |

## Model Evaluation

The model performance is evaluated using:

- **Training Accuracy:** Measures the model's accuracy on training data.
- **Testing Accuracy:** Measures the model's accuracy on testing data.
- **ROC-AUC Score:** Evaluates the model's ability to distinguish between the two classes.
- **Confusion Matrix:** Shows the number of correct and incorrect predictions.
- **Classification Report:** Provides precision, recall, F1-score, and support for each class.

## Visualization

The project generates visualizations to support the model evaluation:

- `confusion_matrix_hasil.png` – Displays the confusion matrix.
- `distribusi_kelas.png` – Displays the distribution of benign and malignant classes.

## Installation

Clone this repository:

```bash
git clone https://github.com/yusmarohms/random-forest.git
```

Navigate to the project directory:

```bash
cd random-forest
```

Install the required libraries:

```bash
pip install pandas matplotlib scikit-learn
```

## How to Run

Run the Python script:

```bash
python tugas_machine_learning_klasifikasi.py
```

The program will display the model evaluation results and generate visualization outputs.

## Project Structure

```text
random-forest/
│
├── README.md
└── tugas_machine_learning_klasifikasi.py
```

The visualization files are generated after running the Python script.

## Learning Outcomes

Through this project, I gained experience in:

- Understanding supervised machine learning.
- Implementing the Random Forest classification algorithm.
- Preparing and splitting datasets.
- Training and evaluating machine learning models.
- Interpreting classification metrics.
- Visualizing machine learning results using Matplotlib.

## Author

**Yusma Rohmatus Sholikha**

GitHub: [yusmarohms](https://github.com/yusmarohms)

---

**Disclaimer:** This project is intended for educational purposes only. It is not a medical diagnostic tool and should not be used for clinical decision-making.
