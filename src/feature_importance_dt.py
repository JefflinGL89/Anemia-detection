import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

def load_and_prep_data(filepath):
    """
    Loads the dataset and encodes 'Country' (India=0, Italy=1).
    """
    try:
        df = pd.read_csv(filepath)
    except FileNotFoundError:
        print(f"Error: Could not find file at {filepath}. Please check the path.")
        return None, None, None
        
    df['Country_Encoded'] = df['Country'].map({'India': 0, 'Italy': 1})
    df = df.dropna(subset=['Country_Encoded'])
    
    feature_cols = ['Mean_L_norm', 'Mean_A_norm', 'Mean_EI_norm', 'Mean_R_norm', 'Country_Encoded']
    target_col = 'Label'
    
    return df, feature_cols, target_col

def extract_and_plot_importances(df, feature_cols, target_col):
    """
    Trains a Decision Tree and extracts feature importances.
    
    Decision Trees calculate importance based on how much each feature 
    decreases the 'impurity' (confusion) of the classes at each split.
    """
    X = df[feature_cols]
    y = df[target_col]
    
    # Standardizing is not strictly required for Decision Trees, 
    # but we keep the split consistent with your pipeline.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    
    # Initialize and train the Decision Tree
    dt_model = DecisionTreeClassifier(max_depth=None, random_state=42)
    dt_model.fit(X_train, y_train)
    
    # Extract importances and map them to feature names
    importances = dt_model.feature_importances_
    
    # Create a DataFrame for easy sorting and printing
    importance_df = pd.DataFrame({
        'Feature': feature_cols,
        'Importance': importances
    }).sort_values(by='Importance', ascending=False)
    
    # Print the results in a clean table
    print("\n" + "="*45)
    print(" DECISION TREE FEATURE IMPORTANCES")
    print("="*45)
    print(f"{'Feature Name':<20} | {'Importance Weight':<20}")
    print("-" * 45)
    for index, row in importance_df.iterrows():
        # Multiply by 100 to show as a percentage
        print(f"{row['Feature']:<20} | {row['Importance']*100:>5.2f}%")
    print("="*45 + "\n")
    
    # Plotting the results using matplotlib
    plt.figure(figsize=(10, 6))
    plt.barh(importance_df['Feature'], importance_df['Importance'], color='skyblue')
    plt.xlabel('Importance (Percentage of Total Splitting Power)')
    plt.ylabel('Features')
    plt.title('Feature Importances in Anemia Detection (Decision Tree)')
    plt.gca().invert_yaxis() # Put the most important feature at the top
    
    print("Saving plot to 'feature_importance_plot.png'...")
    plt.savefig('feature_importance_plot.png', bbox_inches='tight')
    print("Plot saved successfully. Close the popup window to end the script.")
    
    plt.show()

if __name__ == "__main__":
    FILE_PATH = "data/features/features_normalized.csv"
    
    print("Analyzing feature importances...\n")
    
    df, features, target = load_and_prep_data(FILE_PATH)
    if df is not None:
        extract_and_plot_importances(df, features, target)