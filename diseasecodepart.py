# =========================================================
# 0. Install packages
# =========================================================
!pip install -q scikit-learn pandas imbalanced-learn matplotlib

# =========================================================
# 1. Imports
# =========================================================
import numpy as np
import pandas as pd
import random
import warnings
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

warnings.filterwarnings("ignore")

# =========================================================
# 2. Helper functions
# =========================================================
def risk_level(p):
    if p < 30:
        return "Low Risk"
    elif p <= 60:
        return "Medium Risk"
    else:
        return "High Risk"

def safe_prob(p):
    return round(max(1.0, min(p, 99.0)), 2)

def get_float(label, lo, hi):
    while True:
        try:
            v = float(input(f"{label} [{lo}–{hi}]: "))
            if lo <= v <= hi:
                return v
            print("❌ Out of realistic range")
        except:
            print("❌ Enter numeric value only")

def get_int(label, allowed):
    while True:
        try:
            v = int(input(f"{label} {allowed}: "))
            if v in allowed:
                return v
            print("❌ Invalid option")
        except:
            print("❌ Enter integer only")

def plot_graphs(metrics_df, models, X_test, y_test):
    # -------- BAR CHART --------
    metrics_df.set_index("Model")[["Accuracy", "F1", "ROC-AUC"]].plot(
        kind="bar", figsize=(8,5)
    )
    plt.title("Model Performance Comparison")
    plt.ylabel("Score")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.show()

    # -------- ROC CURVES --------
    plt.figure(figsize=(7,6))
    for name, model in models.items():
        y_prob = model.predict_proba(X_test)[:,1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc(fpr,tpr):.2f})")

    plt.plot([0,1],[0,1],'--',color='gray')
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve Comparison")
    plt.legend()
    plt.tight_layout()
    plt.show()

# =========================================================
# 3. Load datasets
# =========================================================
heart_df = pd.read_csv(
    "https://raw.githubusercontent.com/mrdbourke/zero-to-mastery-ml/master/data/heart-disease.csv"
)
diab_df = pd.read_csv(
    "https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv"
)

# =========================================================
# 4. Disease selection
# =========================================================
print("\nWhich disease would you like to analyze?")
print("1 → Heart Disease")
print("2 → Diabetes")

choice = input("Enter choice (1/2): ")

if choice == "1":
    df = heart_df
    target = "target"
    disease = "HEART DISEASE"

    ranges = {
        "age": ("float", 18, 100),
        "sex": ("sex",),
        "cp": ("int", [0,1,2,3]),
        "trestbps": ("float", 90, 200),
        "chol": ("float", 120, 600),
        "fbs": ("int", [0,1]),
        "restecg": ("int", [0,1,2]),
        "thalach": ("float", 70, 220),
        "exang": ("int", [0,1]),
        "oldpeak": ("float", 0.0, 6.0),
        "slope": ("int", [0,1,2]),
        "ca": ("int", [0,1,2,3,4]),
        "thal": ("int", [1,2,3])
    }

elif choice == "2":
    df = diab_df
    target = "Outcome"
    disease = "DIABETES"

    ranges = {
        "Pregnancies": ("int", list(range(0,16))),
        "Glucose": ("float", 70, 300),
        "BloodPressure": ("float", 50, 180),
        "SkinThickness": ("float", 0, 99),
        "Insulin": ("float", 0, 900),
        "BMI": ("float", 15, 60),
        "DiabetesPedigreeFunction": ("float", 0.0, 2.5),
        "Age": ("float", 18, 100)
    }

else:
    print("❌ Invalid choice")
    exit()

# =========================================================
# 5. Preprocessing
# =========================================================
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

# =========================================================
# 6. Models
# =========================================================
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42)
}

metrics = []

for name, model in models.items():
    model.fit(X_train, y_train)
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
best_row = metrics_df.sort_values(
    by=["F1","ROC-AUC"], ascending=False
).iloc[0]

# =========================================================
# 7. Mode selection
# =========================================================
print("\nChoose Mode:")
print("1 → Automatic (dataset)")
print("2 → Manual (user input)")

mode = input("Enter choice (1/2): ")

# =========================================================
# 8A. AUTOMATIC MODE
# =========================================================
if mode == "1":
    n = int(input("\nHow many patient outputs do you want? "))
    idxs = random.sample(range(len(X_test)), min(n, len(X_test)))

    print(f"\n🔍 {disease} – AUTOMATIC RESULTS")

    for i, idx in enumerate(idxs, 1):
        print(f"\nPatient {i}")
        for name, model in models.items():
            p = safe_prob(model.predict_proba([X_test[idx]])[0][1] * 100)
            print(f"{name}: {p}% → {risk_level(p)}")

    print("\n🏆 BEST MODEL METRICS")
    print(best_row)

    print("\n📊 MODEL COMPARISON GRAPHS")
    plot_graphs(metrics_df, models, X_test, y_test)

# =========================================================
# 8B. MANUAL MODE
# =========================================================
elif mode == "2":
    print(f"\n🧑 {disease} – MANUAL INPUT MODE")

    user_vals = []
    for col in X.columns:
        rule = ranges[col]
        if rule[0] == "float":
            user_vals.append(get_float(col, rule[1], rule[2]))
        elif rule[0] == "int":
            user_vals.append(get_int(col, rule[1]))
        elif rule[0] == "sex":
            s = input("Sex (male/female): ").lower()
            user_vals.append(1 if s in ["male","m"] else 0)

    user_scaled = pipe.transform([user_vals])

    print("\n📊 MODEL-WISE PREDICTIONS")
    for name, model in models.items():
        p = safe_prob(model.predict_proba(user_scaled)[0][1] * 100)
        print(f"{name}: {p}% → {risk_level(p)}")

    print("\n🏆 BEST MODEL METRICS")
    print(best_row)

else:
    print("❌ Invalid mode")
