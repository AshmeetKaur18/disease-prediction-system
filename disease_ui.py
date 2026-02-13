import streamlit as st
import numpy as np
import pandas as pd
import random
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve, auc
)
from imblearn.over_sampling import SMOTE

import seaborn as sns

# Page Config
st.set_page_config(
    page_title="Disease Prediction System",
    page_icon="🏥",
    layout="wide"
)

# Custom CSS for better look
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .stButton>button {
        width: 100%;
        background-color: #ff4b4b;
        color: white;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
    }
    </style>
""", unsafe_allow_html=True)

# Helper Functions
def risk_level(p):
    if p < 30:
        return "Low Risk 🟢"
    elif p <= 60:
        return "Medium Risk 🟡"
    else:
        return "High Risk 🔴"

def get_recommendation(p, disease):
    if p < 30:
        return "✅ **Good Condition:** Maintain your healthy lifestyle. Regular exercise and balanced diet are key."
    elif p <= 60:
        return "⚠️ **Caution:** Moderate risk detected. Consider consulting a doctor for a checkup and monitor your health metrics."
    else:
        return f"🚨 **High Risk Warning:** Strong indicators for {disease}. Please consult a specialist immediately."

def safe_prob(p):
    return round(max(1.0, min(p, 99.0)), 2)

# Data Loading & Training (Cached)
@st.cache_resource
def load_and_train_models(disease_choice):
    # Load Data
    if disease_choice == "Heart Disease":
        df = pd.read_csv("https://raw.githubusercontent.com/mrdbourke/zero-to-mastery-ml/master/data/heart-disease.csv")
        target = "target"
    else:  # Diabetes
        df = pd.read_csv("https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv")
        target = "Outcome"

    # Preprocessing
    X = df.drop(target, axis=1)
    y = df[target]

    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    X_scaled = pipe.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, stratify=y, random_state=42
    )

    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)

    # Models
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42)
    }

    trained_models = {}
    metrics = []

    for name, model in models.items():
        model.fit(X_train, y_train)
        trained_models[name] = model
        
        pred = model.predict(X_test)
        prob = model.predict_proba(X_test)[:,1]

        metrics.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred),
            "Recall": recall_score(y_test, pred),
            "F1": f1_score(y_test, pred),
            "ROC-AUC": roc_auc_score(y_test, prob)
        })

    metrics_df = pd.DataFrame(metrics)
    best_row = metrics_df.sort_values(by=["F1", "ROC-AUC"], ascending=False).iloc[0]
    
    return trained_models, metrics_df, best_row, pipe, X_test, y_test, X.columns, df

# Sidebar
st.sidebar.title("🏥 Settings")
disease_choice = st.sidebar.selectbox("Select Disease", ["Heart Disease", "Diabetes"])

# Main App
st.title(f"{disease_choice} Prediction System")
st.markdown("---")

# Load models
with st.spinner('Training models... Please wait...'):
    models, metrics_df, best_row, pipe, X_test, y_test, feature_names, df = load_and_train_models(disease_choice)

# Tabs
tab1, tab2, tab3, tab4 = st.tabs(["📊 Model Performance", "🔍 Data Analysis", "🧑‍⚕️ Manual Prediction", "🤖 Batch Prediction"])

# Tab 1: Performance
with tab1:
    st.header("Model Performance Metrics")
    
    # Display Best Model
    st.success(f"🏆 Best Model: **{best_row['Model']}** with F1-Score: {best_row['F1']:.2f}")

    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Metrics Comparison")
        st.dataframe(metrics_df.style.highlight_max(axis=0, color='lightgreen'), use_container_width=True)
        
        # Bar Chart
        fig_bar, ax_bar = plt.figure(figsize=(8, 5)), plt.gca()
        metrics_df.set_index("Model")[["Accuracy", "F1", "ROC-AUC"]].plot(kind="bar", ax=ax_bar)
        plt.title("Model Performance Comparison")
        plt.ylabel("Score")
        plt.xticks(rotation=0)
        plt.tight_layout()
        st.pyplot(fig_bar)

    with col2:
        st.subheader("ROC Curves")
        fig_roc, ax_roc = plt.figure(figsize=(7, 6)), plt.gca()
        for name, model in models.items():
            y_prob = model.predict_proba(X_test)[:,1]
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            plt.plot(fpr, tpr, label=f"{name} (AUC={auc(fpr,tpr):.2f})")
        
        plt.plot([0,1],[0,1],'--',color='gray')
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve Comparison")
        plt.legend()
        st.pyplot(fig_roc)
        
    st.markdown("---")
    st.subheader("🌟 Feature Importance (Random Forest)")
    rf_model = models["Random Forest"]
    importances = rf_model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    fig_feat, ax_feat = plt.figure(figsize=(10, 6)), plt.gca()
    plt.title("Feature Importance")
    plt.bar(range(len(importances)), importances[indices], align="center")
    plt.xticks(range(len(importances)), [feature_names[i] for i in indices], rotation=45)
    plt.tight_layout()
    st.pyplot(fig_feat)

# Tab 2: Data Analysis
with tab2:
    st.header("Exploratory Data Analysis")
    
    st.subheader("Dataset Preview")
    st.dataframe(df.head())
    
    st.subheader("Data Statistics")
    st.dataframe(df.describe())
    
    st.subheader("Correlation Heatmap")
    fig_corr, ax_corr = plt.figure(figsize=(10, 8)), plt.gca()
    sns.heatmap(df.corr(), annot=True, cmap="coolwarm", fmt=".2f", ax=ax_corr)
    st.pyplot(fig_corr)

# Tab 3: Manual Prediction
with tab3:
    st.header("Enter Patient Details")
    
    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        user_vals = {}
        
        # Dynamic Input Fields based on Disease
        if disease_choice == "Heart Disease":
            ranges = {
                "age": ("number", 18, 100),
                "sex": ("selectbox", ["Female", "Male"]),
                "cp": ("selectbox", [0,1,2,3]),
                "trestbps": ("number", 90, 200),
                "chol": ("number", 120, 600),
                "fbs": ("selectbox", [0,1]),
                "restecg": ("selectbox", [0,1,2]),
                "thalach": ("number", 70, 220),
                "exang": ("selectbox", [0,1]),
                "oldpeak": ("number", 0.0, 6.0),
                "slope": ("selectbox", [0,1,2]),
                "ca": ("selectbox", [0,1,2,3,4]),
                "thal": ("selectbox", [1,2,3])
            }
        else: # Diabetes
            ranges = {
                "Pregnancies": ("number", 0, 15),
                "Glucose": ("number", 70, 300),
                "BloodPressure": ("number", 50, 180),
                "SkinThickness": ("number", 0, 99),
                "Insulin": ("number", 0, 900),
                "BMI": ("number", 15.0, 60.0),
                "DiabetesPedigreeFunction": ("number", 0.0, 2.5),
                "Age": ("number", 18, 100)
            }

        # Create inputs
        for i, (feature, rule) in enumerate(ranges.items()):
            with col1 if i % 2 == 0 else col2:
                if rule[0] == "number":
                    step = 0.1 if isinstance(rule[1], float) or isinstance(rule[2], float) else 1
                    user_vals[feature] = st.number_input(f"{feature}", min_value=rule[1], max_value=rule[2], step=step)
                elif rule[0] == "selectbox":
                    user_vals[feature] = st.selectbox(f"{feature}", rule[1])

        submit = st.form_submit_button("Predict Risk")

    if submit:
        # Preprocess Input
        input_data = []
        for feature in feature_names:
            val = user_vals[feature]
            # Convert Sex back to 0/1 for Heart Disease
            if feature == "sex" and isinstance(val, str):
                val = 1 if val == "Male" else 0
            input_data.append(val)
            
        user_scaled = pipe.transform([input_data])
        
        st.subheader("Prediction Results")
        res_cols = st.columns(3)
        
        # Determine overall risk based on best model
        best_model_name = best_row['Model']
        best_model_prob = safe_prob(models[best_model_name].predict_proba(user_scaled)[0][1] * 100)
        
        st.info(get_recommendation(best_model_prob, disease_choice))
        
        for i, (name, model) in enumerate(models.items()):
            p = safe_prob(model.predict_proba(user_scaled)[0][1] * 100)
            risk = risk_level(p)
            with res_cols[i]:
                st.metric(label=name, value=f"{p}%", delta=risk)

# Tab 4: Automatic Mode
with tab4:
    st.header("Batch Prediction (Random Samples)")
    n_samples = st.slider("Number of samples", 1, 10, 3)
    
    if st.button("Generate Random Predictions"):
        idxs = random.sample(range(len(X_test)), min(n_samples, len(X_test)))
        
        for i, idx in enumerate(idxs, 1):
            with st.expander(f"Patient Sample #{i}", expanded=True):
                cols = st.columns(len(models))
                for j, (name, model) in enumerate(models.items()):
                    p = safe_prob(model.predict_proba([X_test[idx]])[0][1] * 100)
                    cols[j].metric(name, f"{p}%", risk_level(p))

