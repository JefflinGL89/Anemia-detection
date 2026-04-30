import os
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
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

def train_and_evaluate(X, y):
    """
    Runs 5-Fold Stratified CV with SMOTE and specific scaling rules per model.
    """
    # 1. Initialize CV
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    # 2. Define Models
    # Group 1: Requires Scaling (Distance/Gradient based)
    models_needing_scaling = {
        "Logistic Regression": LogisticRegression(max_iter=3000, random_state=42),
        "SVM (RBF)": SVC(kernel='rbf', probability=True, random_state=42)
    }
    
    # Group 2: No Scaling Required (Tree based)
    models_no_scaling = {
        "Random Forest": RandomForestClassifier(n_estimators=500, random_state=42),
        "Extra Trees": ExtraTreesClassifier(n_estimators=500, random_state=42),
        "XGBoost": XGBClassifier(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            use_label_encoder=False,
            eval_metric='logloss',
            random_state=42
        )
    }
    
    # Store results
    results = {}
    all_models = {**models_needing_scaling, **models_no_scaling}
    for name in all_models:
        results[name] = {'acc': [], 'prec': [], 'rec': [], 'f1': []}
        
    print("Starting 5-Fold Stratified Cross Validation with SMOTE...\n")

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
        # Base Split
        X_train_raw, X_test_raw = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        # Initialize SMOTE
        smote = SMOTE(random_state=42)

        # -------------------------------------------------------
        # PIPELINE A: MODELS REQUIRING SCALING (LR, SVM)
        # Order: Split -> Scale -> SMOTE -> Train
        # Why? SMOTE uses k-NN, which relies on Euclidean distance. 
        # If features aren't scaled, SMOTE generates poor synthetic points.
        # -------------------------------------------------------
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_raw)
        X_test_scaled = scaler.transform(X_test_raw)
        
        X_train_scaled_smote, y_train_scaled_smote = smote.fit_resample(X_train_scaled, y_train)
        
        for name, model in models_needing_scaling.items():
            model.fit(X_train_scaled_smote, y_train_scaled_smote)
            y_pred = model.predict(X_test_scaled)
            
            results[name]['acc'].append(accuracy_score(y_test, y_pred))
            results[name]['prec'].append(precision_score(y_test, y_pred, zero_division=0))
            results[name]['rec'].append(recall_score(y_test, y_pred, zero_division=0))
            results[name]['f1'].append(f1_score(y_test, y_pred, zero_division=0))

        # -------------------------------------------------------
        # PIPELINE B: MODELS NOT REQUIRING SCALING (RF, ET, XGB)
        # Order: Split -> SMOTE -> Train
        # Scaling is unnecessary for trees.
        # -------------------------------------------------------
        X_train_smote, y_train_smote = smote.fit_resample(X_train_raw, y_train)
        
        for name, model in models_no_scaling.items():
            model.fit(X_train_smote, y_train_smote)
            y_pred = model.predict(X_test_raw)
            
            results[name]['acc'].append(accuracy_score(y_test, y_pred))
            results[name]['prec'].append(precision_score(y_test, y_pred, zero_division=0))
            results[name]['rec'].append(recall_score(y_test, y_pred, zero_division=0))
            results[name]['f1'].append(f1_score(y_test, y_pred, zero_division=0))
            
        print(f"Fold {fold} Completed.")

    # 3. Print Final Aggregated Results
    print("\n" + "="*80)
    print(f"{'MODEL NAME':<25} | {'ACCURACY (Mean ± Std)':<25} | {'PRECISION':<10} | {'RECALL':<10} | {'F1':<10}")
    print("="*80)
    
    for name, metrics in results.items():
        mean_acc = np.mean(metrics['acc'])
        std_acc = np.std(metrics['acc'])
        mean_prec = np.mean(metrics['prec'])
        mean_rec = np.mean(metrics['rec'])
        mean_f1 = np.mean(metrics['f1'])
        
        print(f"{name:<25} | {mean_acc:.4f} ± {std_acc:.4f}        | {mean_prec:.4f}     | {mean_rec:.4f}     | {mean_f1:.4f}")
    
    print("="*80 + "\n")

if __name__ == "__main__":
    # Define file path
    BASE_DIR = "submission"
    DATA_PATH = os.path.join(BASE_DIR, "data", "features_india_raw_v2.csv")
    
    print("--- Starting India Dataset (V2) Training Pipeline ---\n")
    try:
        X, y = load_data(DATA_PATH)
        train_and_evaluate(X, y)
    except Exception as e:
        print(f"\nExecution aborted: {e}")