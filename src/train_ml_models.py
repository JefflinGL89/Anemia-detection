import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

def load_data(filepath):
    """
    Step 1: Loads the dataset and selects only the normalized features.
    We also keep 'Country' for the cross-country validation step.
    """
    try:
        df = pd.read_csv(filepath)
    except FileNotFoundError:
        print(f"Error: Could not find file at {filepath}. Please check the path.")
        return None
        
    feature_cols = ['Mean_L_norm', 'Mean_A_norm', 'Mean_EI_norm', 'Mean_R_norm']
    target_col = 'Label'
    
    # Ensure all required columns exist
    required_cols = feature_cols + [target_col, 'Country']
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")
            
    return df, feature_cols, target_col

def split_data(df, feature_cols, target_col):
    """
    Step 2: Splits data into train and test sets using stratification.
    
    Why stratification is used: 
    It ensures that the proportion of anemic to non-anemic samples remains 
    identical in both the training and testing sets. This prevents the model 
    from training on a skewed distribution and failing on the minority class.
    """
    X = df[feature_cols]
    y = df[target_col]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=0.20, 
        stratify=y, 
        random_state=42
    )
    
    print("\n--- Class Distribution After Split ---")
    print("Training set:")
    print(y_train.value_counts(normalize=True).round(3) * 100)
    print("\nTest set:")
    print(y_test.value_counts(normalize=True).round(3) * 100)
    print("--------------------------------------\n")
    
    return X_train, X_test, y_train, y_test

def standardize_data(X_train, X_test):
    """
    Step 3: Standardizes features to have mean=0 and variance=1.
    
    Why scaling is done AFTER the split:
    This is critical to prevent 'data leakage'. If we scaled the entire dataset 
    before splitting, information about the test set (its mean and variance) 
    would 'leak' into the training process, leading to artificially high accuracy.
    """
    scaler = StandardScaler()
    
    # Fit ONLY on training data, then transform both
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Convert back to DataFrames for easier handling (optional but clean)
    X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns)
    
    return X_train_scaled, X_test_scaled

def evaluate_model(model_name, y_true, y_pred):
    """
    Step 5: Computes and prints evaluation metrics in the requested format.
    """
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    
    print(f"===== {model_name} Results =====")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1:        {f1:.4f}")
    print("Confusion Matrix:")
    print(cm)
    print("=================================\n")

def train_models(X_train_scaled, y_train, X_test_scaled, y_test):
    """
    Step 4: Trains KNN, SVM, and Decision Tree on the scaled training data.
    """
    # Initialize models
    models = {
        "KNN (k=5)": KNeighborsClassifier(n_neighbors=5),
        "SVM (RBF Kernel)": SVC(kernel='rbf'),
        "Decision Tree": DecisionTreeClassifier(max_depth=None, random_state=42)
    }
    
    # Train and evaluate each model
    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        evaluate_model(name, y_test, y_pred)

def cross_country_validation(df, feature_cols, target_col):
    """
    Step 6: Performs cross-country generalization tests.
    
    Why cross-country validation matters:
    Medical AI often suffers from dataset bias (e.g., lighting, camera quality, 
    or demographic phenotypes specific to one region). By training on one country 
    and testing exclusively on another, we measure the model's true robustness 
    and real-world clinical applicability.
    """
    print("\n" + "#"*45)
    print("### CROSS-COUNTRY VALIDATION EXPERIMENTS ###")
    print("#"*45 + "\n")
    
    # --- Experiment A: Train Italy, Test India ---
    df_italy = df[df['Country'] == 'Italy']
    df_india = df[df['Country'] == 'India']
    
    X_train_A = df_italy[feature_cols]
    y_train_A = df_italy[target_col]
    X_test_A = df_india[feature_cols]
    y_test_A = df_india[target_col]
    
    # Standardize internally for Exp A
    scaler_A = StandardScaler()
    X_train_scaled_A = scaler_A.fit_transform(X_train_A)
    X_test_scaled_A = scaler_A.transform(X_test_A)
    
    knn_A = KNeighborsClassifier(n_neighbors=5)
    knn_A.fit(X_train_scaled_A, y_train_A)
    y_pred_A = knn_A.predict(X_test_scaled_A)
    
    print("--- Experiment A: Train Italy -> Test India ---")
    evaluate_model("KNN (Cross-Country A)", y_test_A, y_pred_A)
    
    # --- Experiment B: Train India, Test Italy ---
    X_train_B = df_india[feature_cols]
    y_train_B = df_india[target_col]
    X_test_B = df_italy[feature_cols]
    y_test_B = df_italy[target_col]
    
    # Standardize internally for Exp B
    scaler_B = StandardScaler()
    X_train_scaled_B = scaler_B.fit_transform(X_train_B)
    X_test_scaled_B = scaler_B.transform(X_test_B)
    
    knn_B = KNeighborsClassifier(n_neighbors=5)
    knn_B.fit(X_train_scaled_B, y_train_B)
    y_pred_B = knn_B.predict(X_test_scaled_B)
    
    print("--- Experiment B: Train India -> Test Italy ---")
    evaluate_model("KNN (Cross-Country B)", y_test_B, y_pred_B)


if __name__ == "__main__":
    # Define file path
    FILE_PATH = "data/features/features_normalized.csv"
    
    print("Starting ML Pipeline for Anemia Detection...\n")
    
    # Step 1: Load Data
    data = load_data(FILE_PATH)
    if data is not None:
        df, features, target = data
        
        # Step 2: Split Data
        X_train, X_test, y_train, y_test = split_data(df, features, target)
        
        # Step 3: Standardize Data
        X_train_scaled, X_test_scaled = standardize_data(X_train, X_test)
        
        # Step 4 & 5: Train and Evaluate Models
        print("\n" + "#"*40)
        print("### STANDARD TRAIN-TEST EVALUATION ###")
        print("#"*40 + "\n")
        train_models(X_train_scaled, y_train, X_test_scaled, y_test)
        
        # Step 6: Cross-Country Validation
        cross_country_validation(df, features, target)
        
        print("Pipeline execution complete.")