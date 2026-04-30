import os
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def load_data(filepath):
    """
    Loads the feature dataset and separates features (X) from the target (y).
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"CRITICAL ERROR: Data file not found at {filepath}")
        
    df = pd.read_csv(filepath)
    
    if 'Label' not in df.columns:
        raise ValueError("The dataset must contain a 'Label' column.")
        
    X = df.drop(columns=['Label']).values
    y = df['Label'].values
    
    print(f"Dataset Loaded: {len(df)} samples.")
    print(f"Class Distribution -> 0 (Negative): {sum(y==0)}, 1 (Positive): {sum(y==1)}\n")
    
    return X, y

def evaluate_models(X, y):
    """
    Evaluates Logistic Regression and Random Forest using 5-Fold Stratified CV.
    Handles class imbalance with SMOTE applied strictly inside the fold.
    """
    # Initialize Cross-Validation
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    # Dictionaries to store metrics across folds
    metrics_lr = {'acc': [], 'prec': [], 'rec': [], 'f1': []}
    metrics_rf = {'acc': [], 'prec': [], 'rec': [], 'f1': []}
    
    print("Starting 5-Fold Stratified Cross Validation with SMOTE...\n")
    
    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
        # 1. Split Data
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        # Initialize SMOTE
        smote = SMOTE(random_state=42)
        
        # ==========================================
        # RANDOM FOREST PIPELINE (No Scaling Needed)
        # ==========================================
        # Apply SMOTE directly to the unscaled training data
        X_train_rf_smote, y_train_rf_smote = smote.fit_resample(X_train, y_train)
        
        rf = RandomForestClassifier(n_estimators=300, random_state=42)
        rf.fit(X_train_rf_smote, y_train_rf_smote)
        y_pred_rf = rf.predict(X_test)
        
        metrics_rf['acc'].append(accuracy_score(y_test, y_pred_rf))
        metrics_rf['prec'].append(precision_score(y_test, y_pred_rf, zero_division=0))
        metrics_rf['rec'].append(recall_score(y_test, y_pred_rf, zero_division=0))
        metrics_rf['f1'].append(f1_score(y_test, y_pred_rf, zero_division=0))
        
        # ==========================================
        # LOGISTIC REGRESSION PIPELINE (Requires Scaling)
        # ==========================================
        # Fit scaler ONLY on training data
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Apply SMOTE to the scaled training data
        X_train_lr_smote, y_train_lr_smote = smote.fit_resample(X_train_scaled, y_train)
        
        lr = LogisticRegression(max_iter=2000, random_state=42)
        lr.fit(X_train_lr_smote, y_train_lr_smote)
        y_pred_lr = lr.predict(X_test_scaled)
        
        metrics_lr['acc'].append(accuracy_score(y_test, y_pred_lr))
        metrics_lr['prec'].append(precision_score(y_test, y_pred_lr, zero_division=0))
        metrics_lr['rec'].append(recall_score(y_test, y_pred_lr, zero_division=0))
        metrics_lr['f1'].append(f1_score(y_test, y_pred_lr, zero_division=0))
        
        print(f"Fold {fold} Completed.")

    # Print Final Results
    print("\n" + "="*45)
    print(" RANDOM FOREST RESULTS (ITALY DATASET)")
    print("="*45)
    print(f"Mean Accuracy:  {np.mean(metrics_rf['acc']):.4f} (Std: {np.std(metrics_rf['acc']):.4f})")
    print(f"Mean Precision: {np.mean(metrics_rf['prec']):.4f}")
    print(f"Mean Recall:    {np.mean(metrics_rf['rec']):.4f}")
    print(f"Mean F1 Score:  {np.mean(metrics_rf['f1']):.4f}")
    
    print("\n" + "="*45)
    print(" LOGISTIC REGRESSION RESULTS (ITALY DATASET)")
    print("="*45)
    print(f"Mean Accuracy:  {np.mean(metrics_lr['acc']):.4f} (Std: {np.std(metrics_lr['acc']):.4f})")
    print(f"Mean Precision: {np.mean(metrics_lr['prec']):.4f}")
    print(f"Mean Recall:    {np.mean(metrics_lr['rec']):.4f}")
    print(f"Mean F1 Score:  {np.mean(metrics_lr['f1']):.4f}")
    print("="*45 + "\n")


if __name__ == "__main__":
    # Define file path
    BASE_DIR = "submission"
    DATA_PATH = os.path.join(BASE_DIR, "data", "features_italy_raw.csv")
    
    print("--- Starting Italy Dataset Training Pipeline ---\n")
    try:
        X, y = load_data(DATA_PATH)
        evaluate_models(X, y)
    except Exception as e:
        print(f"\nExecution aborted: {e}")