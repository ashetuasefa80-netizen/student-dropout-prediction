"""
Machine Learning-Based Early Prediction of Student Dropout
Model: Logistic Regression
Authors: Mulisa Zenbaba & Ashetu Asefa
Institution: Madda Walabu University, 2026
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)


# ── 1. Data Loading ──────────────────────────────────────────────────────────

def load_data(filepath='student_dropout_dataset.csv'):
    data = pd.read_csv(filepath)
    print(f"[Data Loading] Loaded {len(data)} records, {data.shape[1]} features")
    return data


# ── 2. Data Preprocessing ────────────────────────────────────────────────────

def preprocess(data):
    df = data.copy()

    # 2.1 Data Cleaning — remove duplicates, handle invalid values
    df.drop_duplicates(inplace=True)

    # 2.2 Missing Value Handling
    for col in df.select_dtypes(include='number').columns:
        df[col] = df[col].fillna(df[col].median())
    for col in df.select_dtypes(include='str').columns:
        df[col] = df[col].fillna(df[col].mode()[0])

    # 2.3 Data Encoding — Label Encoding for categorical features
    le = LabelEncoder()
    for col in ['Gender', 'Department', 'Family_Income']:
        df[col] = le.fit_transform(df[col])

    print(f"[Preprocessing] Clean shape: {df.shape}")
    return df


# ── 3. Feature Selection ─────────────────────────────────────────────────────

FEATURES = ['Attendance_Rate', 'GPA', 'Assignment_Score',
            'Previous_Failures', 'Family_Income', 'Gender', 'Department']
TARGET = 'Dropout_Status'

def select_features(df):
    X = df[FEATURES]
    y = df[TARGET]
    print(f"[Feature Selection] Features: {FEATURES}")
    return X, y


# ── 4. Model Development ─────────────────────────────────────────────────────

def build_model():
    """
    Logistic Regression: P(Y=1) = 1 / (1 + e^-(b0 + b1x1 + ... + bnxn))
    """
    return LogisticRegression(max_iter=1000, random_state=42)


def train(filepath='student_dropout_dataset.csv'):
    data = load_data(filepath)
    df = preprocess(data)
    X, y = select_features(df)

    # 4.4 Feature Scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 3.8 Training/Testing Split — 80% / 20%
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"[Split] Train: {len(X_train)}, Test: {len(X_test)}")

    # Model Training
    model = build_model()
    model.fit(X_train, y_train)
    print("[Training] Logistic Regression model trained.")

    # Save artifacts
    joblib.dump(model, 'model.pkl')
    joblib.dump(scaler, 'scaler.pkl')

    return model, scaler, X_test, y_test


# ── 5. Evaluation ─────────────────────────────────────────────────────────────

def evaluate(model, X_test, y_test):
    y_pred = model.predict(X_test)

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec  = recall_score(y_test, y_pred, zero_division=0)
    f1   = f1_score(y_test, y_pred, zero_division=0)
    cm   = confusion_matrix(y_test, y_pred)

    print("\n========== MODEL EVALUATION ==========")
    print(f"  Accuracy  : {acc:.4f}")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  F1-Score  : {f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Continue', 'Dropout']))

    _plot_confusion_matrix(cm)
    _plot_feature_importance(model, FEATURES)
    return {'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1, 'cm': cm}


def _plot_confusion_matrix(cm):
    os.makedirs('outputs', exist_ok=True)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Pred Continue', 'Pred Dropout'],
                yticklabels=['Actual Continue', 'Actual Dropout'])
    plt.title('Confusion Matrix — Student Dropout Prediction')
    plt.tight_layout()
    plt.savefig('outputs/confusion_matrix.png', dpi=150)
    plt.close()
    print("[Evaluation] Confusion matrix saved → outputs/confusion_matrix.png")


def _plot_feature_importance(model, features):
    os.makedirs('outputs', exist_ok=True)
    coef = model.coef_[0]
    feat_df = pd.DataFrame({'Feature': features, 'Coefficient': coef})
    feat_df = feat_df.reindex(feat_df['Coefficient'].abs().sort_values(ascending=True).index)
    colors = ['#dc2626' if c > 0 else '#16a34a' for c in feat_df['Coefficient']]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(feat_df['Feature'].str.replace('_', ' '), feat_df['Coefficient'],
            color=colors, edgecolor='white')
    ax.axvline(0, color='#374151', linewidth=0.8)
    ax.set_title('Feature Importance (Logistic Regression Coefficients)', pad=12)
    ax.set_xlabel('Coefficient Value')
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)
    plt.tight_layout()
    plt.savefig('outputs/feature_importance.png', dpi=150)
    plt.close()
    print("[Evaluation] Feature importance saved → outputs/feature_importance.png")


# ── 7. Cross-Validation ───────────────────────────────────────────────────────

def cross_validate(filepath='student_dropout_dataset.csv'):
    data = load_data(filepath)
    df   = preprocess(data)
    X, y = select_features(df)
    scaler = StandardScaler()
    X_sc   = scaler.fit_transform(X)

    model = build_model()
    scores = cross_val_score(model, X_sc, y, cv=5, scoring='accuracy')
    print(f"\n[Cross-Validation] 5-Fold Accuracy: {scores.mean():.4f} ± {scores.std():.4f}")
    print(f"  Fold scores: {[f'{s:.4f}' for s in scores]}")

    # Save results for app to load instantly
    os.makedirs('outputs', exist_ok=True)
    np.save('outputs/cv_scores.npy', scores)
    return scores


# ── 8. Model Comparison ───────────────────────────────────────────────────────

def compare_models(filepath='student_dropout_dataset.csv'):
    data = load_data(filepath)
    df   = preprocess(data)
    X, y = select_features(df)
    scaler = StandardScaler()
    X_sc   = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(
        X_sc, y, test_size=0.2, random_state=42, stratify=y)

    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Decision Tree':       DecisionTreeClassifier(random_state=42),
        'Random Forest':       RandomForestClassifier(n_estimators=100, random_state=42),
    }

    print("\n========== MODEL COMPARISON ==========")
    results = {}
    for name, m in models.items():
        m.fit(X_train, y_train)
        yp = m.predict(X_test)
        results[name] = {
            'Accuracy':  accuracy_score(y_test, yp),
            'Precision': precision_score(y_test, yp, zero_division=0),
            'Recall':    recall_score(y_test, yp, zero_division=0),
            'F1-Score':  f1_score(y_test, yp, zero_division=0),
        }
        print(f"  {name:22s} | Acc:{results[name]['Accuracy']:.3f} "
              f"| F1:{results[name]['F1-Score']:.3f}")

    # Save comparison chart
    os.makedirs('outputs', exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 4))
    x      = np.arange(len(models))
    width  = 0.2
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    colors  = ['#3b82f6', '#8b5cf6', '#10b981', '#f59e0b']
    for i, (metric, color) in enumerate(zip(metrics, colors)):
        vals = [results[m][metric] for m in models]
        ax.bar(x + i * width, vals, width, label=metric, color=color, alpha=0.85)
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(list(models.keys()))
    ax.set_ylim(0, 1.1)
    ax.set_ylabel('Score')
    ax.set_title('Model Comparison — Logistic Regression vs Decision Tree vs Random Forest')
    ax.legend(loc='upper right', fontsize=8)
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)
    plt.tight_layout()
    plt.savefig('outputs/model_comparison.png', dpi=150)
    plt.close()
    print("[Comparison] Chart saved → outputs/model_comparison.png")
    return results


# ── 6. Prediction ─────────────────────────────────────────────────────────────

def predict_student(student_data: dict):
    """
    Predict dropout risk for a single student.
    student_data keys: Attendance_Rate, GPA, Assignment_Score,
                       Previous_Failures, Family_Income (0=High,1=Low,2=Medium),
                       Gender (0=Female,1=Male), Department (0-4)
    """
    model  = joblib.load('model.pkl')
    scaler = joblib.load('scaler.pkl')

    row = pd.DataFrame([student_data])[FEATURES]
    row_scaled = scaler.transform(row)
    pred = model.predict(row_scaled)[0]
    prob = model.predict_proba(row_scaled)[0][1]

    label = "At Risk" if pred == 1 else "Not At Risk"
    return {'prediction': label, 'dropout_probability': round(float(prob), 4)}


# ── Entry Point ───────────────────────────────────────────────────────────────

if __name__ == '__main__':
    model, scaler, X_test, y_test = train()
    evaluate(model, X_test, y_test)
    cross_validate()
    compare_models()
