# 🏥 Disease Prediction System

A professional web-based application built with **Streamlit** that uses Machine Learning to predict the risk of **Heart Disease** and **Diabetes**.

## 🚀 Features
- **Multi-Disease Support**: Choose between Heart Disease and Diabetes analysis.
- **Model Comparison**: Real-time performance metrics (Accuracy, F1-Score, ROC-AUC) for:
  - Logistic Regression
  - Decision Tree
  - Random Forest
- **Exploratory Data Analysis (EDA)**: Interactive data preview, statistics, and correlation heatmaps.
- **Feature Importance**: Understand which health factors impact the prediction most.
- **Manual Prediction**: Input patient data to get instant risk assessments and health recommendations.
- **Batch Prediction**: Generate random sample predictions for testing.

## 🛠️ Tech Stack
- **Frontend**: Streamlit
- **Machine Learning**: Scikit-learn, Imbalanced-learn (SMOTE)
- **Data Handling**: Pandas, Numpy
- **Visualization**: Matplotlib, Seaborn

## 📋 Installation & Setup

1. **Clone the repository**:
   ```bash
   git clone <your-github-repo-url>
   cd dev_code
   ```

2. **Create a virtual environment**:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the application**:
   ```bash
   streamlit run disease_ui.py
   ```

## 📊 Dataset Sources
- **Heart Disease**: [UCI Machine Learning Repository](https://raw.githubusercontent.com/mrdbourke/zero-to-mastery-ml/master/data/heart-disease.csv)
- **Diabetes**: [Plotly Datasets](https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv)

---
Developed for project purposes to demonstrate Machine Learning implementation in Healthcare.
