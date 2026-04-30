import os
import pandas as pd
import numpy as np

def calculate_cohens_d(group1, group2):
    """
    Calculates Cohen's d for two groups.
    d = (mean1 - mean2) / pooled_std
    pooled_std = sqrt(((n1-1)*std1^2 + (n2-1)*std2^2) / (n1 + n2 - 2))
    """
    n1, n2 = len(group1), len(group2)
    mean1, mean2 = np.mean(group1), np.mean(group2)
    std1, std2 = np.std(group1, ddof=1), np.std(group2, ddof=1)
    
    # Pooled Standard Deviation
    numerator = ((n1 - 1) * std1**2) + ((n2 - 1) * std2**2)
    denominator = n1 + n2 - 2
    
    if denominator == 0:
        return 0.0 # Avoid division by zero for single-sample groups
        
    pooled_std = np.sqrt(numerator / denominator)
    
    if pooled_std == 0:
        return 0.0 # Avoid division by zero if variance is zero
        
    d = (mean1 - mean2) / pooled_std
    return d

def analyze_separation(filepath, country_name):
    """
    Loads dataset, splits by class, and computes Cohen's d for each feature.
    """
    if not os.path.exists(filepath):
        print(f"Error: File not found at {filepath}")
        return

    df = pd.read_csv(filepath)
    
    if 'Label' not in df.columns:
        print(f"Error: 'Label' column missing in {country_name} dataset.")
        return

    # Split by Class
    class0 = df[df['Label'] == 0] # Non-Anemic
    class1 = df[df['Label'] == 1] # Anemic
    
    n0 = len(class0)
    n1 = len(class1)
    
    print("=" * 60)
    print(f" {country_name.upper()} SEPARATION ANALYSIS")
    print(f" Class 0 (Non-Anemic): {n0} samples")
    print(f" Class 1 (Anemic):     {n1} samples")
    print("=" * 60)
    
    if n0 < 2 or n1 < 2:
        print("Error: Not enough samples in one or both classes to compute variance.")
        return

    results = []
    features = [col for col in df.columns if col != 'Label']
    
    for feature in features:
        # Extract data for this feature
        data0 = class0[feature]
        data1 = class1[feature]
        
        # Calculate Cohen's d (Class 1 vs Class 0)
        d = calculate_cohens_d(data1, data0)
        
        results.append({
            'Feature': feature,
            'Mean_0': np.mean(data0),
            'Mean_1': np.mean(data1),
            'Cohen_d': d,
            'Abs_d': abs(d) # For sorting
        })
        
    # Convert to DataFrame and Sort
    results_df = pd.DataFrame(results).sort_values(by='Abs_d', ascending=False)
    
    # --- PRINT TABLE ---
    print(f"{'Feature':<25} | {'Mean_0':<10} | {'Mean_1':<10} | {'Cohen_d':<10}")
    print("-" * 65)
    
    for _, row in results_df.iterrows():
        print(f"{row['Feature']:<25} | {row['Mean_0']:>10.4f} | {row['Mean_1']:>10.4f} | {row['Cohen_d']:>10.4f}")
        
    # --- SUMMARY STATISTICS ---
    strong = len(results_df[results_df['Abs_d'] > 0.8])
    medium = len(results_df[results_df['Abs_d'] > 0.5])
    weak = len(results_df[results_df['Abs_d'] < 0.3])
    
    print("-" * 65)
    print(f"Strong Separation (|d| > 0.8): {strong}")
    print(f"Medium Separation (|d| > 0.5): {medium}")
    print(f"Weak Separation   (|d| < 0.3): {weak}")
    print("\n")

if __name__ == "__main__":
    # Define paths
    BASE_DIR = "submission"
    INDIA_PATH = os.path.join(BASE_DIR, "data", "features_india_raw_v2.csv")
    ITALY_PATH = os.path.join(BASE_DIR, "data", "features_italy_raw_v2.csv")
    
    print("--- Cohen's d Separation Analysis ---\n")
    
    # Analyze India
    analyze_separation(INDIA_PATH, "India")
    
    # Analyze Italy
    analyze_separation(ITALY_PATH, "Italy")