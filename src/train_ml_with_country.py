import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

def load_and_encode_data(filepath):
    """
    Loads the dataset, encodes 'Country', and selects the features.
    India = 0, Italy = 1.
    """
    try:
        df = pd.read_csv(filepath)
    except FileNotFoundError:
        print(f"Error: Could not find file at {filepath}. Please check the path.")
        return None
    
    # Encode Country feature
    country_mapping = {'India': 0, 'Italy': 1}
    df['Country_Encoded'] = df['Country'].map(country_mapping)
    
    if df['Country_Encoded'].isnull().any():
        print("Warning: Some countries were not recognized as India or Italy and will be dropped.")
        df = df.dropna(subset=['Country_Encoded'])
        
    feature_cols = ['Mean_L_norm', 'Mean_A_norm', 'Mean_EI_norm', 'Mean_R_norm', 'Country_Encoded']
    target_col = 'Label'
    
    return df, feature_cols, target_col

def split_data(df, feature_cols, target_col):
    """
    Splits data into train and test sets using stratification (80/20).
    """
    X = df[feature_cols]
    y = df[target_col]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=0.20, 
        stratify=y, 
        random_state=42
    )
    return X_train, X_test, y_train, y_test

def standardize_data(X_train, X_test):
    """
    Standardizes features. Scaler is fit ONLY on training data.
    Note: We are scaling the encoded 'Country' feature alongside the continuous 
    variables. This is necessary for distance-based algorithms like KNN and SVM 
    so the binary 0/1 doesn't skew the distance calculations.
    """
    scaler = StandardScaler()
    
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Convert back to DataFrames to keep things readable
    X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns)
    
    return X_train_scaled, X_test_scaled

def evaluate_model(model_name, y_true, y_pred):
    """
    Computes and prints evaluation metrics clearly.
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

def explain_country_feature_impact():
    """
    Explains the theoretical impact of adding 'Country' as a feature.
    """
    print("\n" + "="*50)
    print(" FEATURE ANALYSIS: ADDING 'COUNTRY'")
    print("="*50)
    
    print("\nWhy adding Country may improve performance:")
    print("By giving the model the country explicitly, you are giving it a 'shortcut'.")
    print("The model can now learn different thresholds for anemia based on geography.")
    print("For example, it might learn: 'If Country=India, use a lower Mean_A_norm")
    print("threshold to predict anemia; if Country=Italy, use a higher one.' This")
    print("reduces confusion caused by the natural distribution shift between the two.")

    

    print("\nWhy this does NOT solve domain generalization:")
    print("Domain generalization means building a model that works anywhere in the world.")
    print("If you deploy this model in a third country (e.g., Brazil), the 'Country'")
    print("feature is useless. Do you input Brazil as 0 or 1? The model hasn't actually")
    print("learned universal, robust rules for detecting anemia from conjunctiva images;")
    print("it has just memorized how to switch its rules between two specific datasets.")
    print("="*50 + "\n")

if __name__ == "__main__":
    FILE_PATH = "data/features/features_normalized.csv"
    
    print("Starting ML Pipeline: Mixed-Country with Encoded Country Feature\n")
    
    data = load_and_encode_data(FILE_PATH)
    if data is not None:
        df, features, target = data
        
        X_train, X_test, y_train, y_test = split_data(df, features, target)
        
        X_train_scaled, X_test_scaled = standardize_data(X_train, X_test)
        
        models = {
            "KNN (k=5)": KNeighborsClassifier(n_neighbors=5),
            "Decision Tree": DecisionTreeClassifier(max_depth=None, random_state=42),
            "SVM (RBF Kernel)": SVC(kernel='rbf')
        }
        
        for name, model in models.items():
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            evaluate_model(name, y_test, y_pred)
            
        explain_country_feature_impact()