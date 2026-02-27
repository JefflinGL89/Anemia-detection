import pandas as pd

def analyze_distribution_shift(filepath):
    """
    Loads the normalized features and calculates the mean and standard deviation
    globally and per country to identify distribution/variance shifts.
    """
    try:
        df = pd.read_csv(filepath)
    except FileNotFoundError:
        print(f"Error: Could not find file at {filepath}. Please check the path.")
        return

    features = ['Mean_L_norm', 'Mean_A_norm', 'Mean_EI_norm', 'Mean_R_norm']
    
    # Ensure columns exist
    for col in features + ['Country']:
        if col not in df.columns:
            print(f"Error: Missing required column '{col}'")
            return

    countries = df['Country'].unique()
    if len(countries) < 2:
        print("Error: Dataset must contain at least two countries for comparison.")
        return

    print("="*60)
    print(" DISTRIBUTION SHIFT ANALYSIS: ITALY VS INDIA")
    print("="*60)

    for feature in features:
        # Global statistics
        overall_std = df[feature].std()
        overall_mean = df[feature].mean()
        
        # Grouped statistics
        grouped = df.groupby('Country')[feature]
        means = grouped.mean()
        stds = grouped.std()

        # Format and print the table
        print(f"\nFeature: {feature}")
        print("-" * 55)
        print(f"{'Metric':<12} | {'Overall':<10} | {'Italy':<10} | {'India':<10}")
        print("-" * 55)
        
        # Safely get values, handling potential missing country names dynamically
        italy_mean = means.get('Italy', float('nan'))
        india_mean = means.get('India', float('nan'))
        italy_std = stds.get('Italy', float('nan'))
        india_std = stds.get('India', float('nan'))

        print(f"{'Mean':<12} | {overall_mean:>10.4f} | {italy_mean:>10.4f} | {india_mean:>10.4f}")
        print(f"{'Std Dev':<12} | {overall_std:>10.4f} | {italy_std:>10.4f} | {india_std:>10.4f}")
        print("-" * 55)


def print_shift_explanations():
    """
    Explains the impact of variance and distribution shifts on ML models.
    """
    print("\n" + "="*60)
    print(" UNDERSTANDING VARIANCE & DISTRIBUTION SHIFT IN ML")
    print("="*60)
    
    print("\n1. Why Variance Differences Matter for ML Models:")
    print("   Models like SVM (RBF) and KNN rely heavily on distance metrics.")
    print("   If 'Country A' has a high variance (wide spread) and 'Country B' has")
    print("   a low variance (tightly clustered) for the same clinical feature,")
    print("   the model assigns different implicit weights to the feature depending")
    print("   on the origin of the data. This violates the assumption that the")
    print("   feature space behaves uniformly, causing the model to overfit to the")
    print("   noisier distribution and underperform on the tighter one.")

    print("\n2. How Variance Shift Affects Decision Boundaries:")
    print("   A decision tree or SVM trained on a high-variance dataset will draw")
    print("   wide, complex decision boundaries to separate the classes. If the")
    print("   test set (from a different country) has low variance, those wide")
    print("   boundaries might completely misalign with the dense clusters of the")
    print("   new data. Conversely, boundaries drawn tightly around low-variance")
    print("   training data will fail to capture the spread of high-variance test")
    print("   data, leading to severe drops in cross-country recall and precision.")
    print("\n" + "="*60)

if __name__ == "__main__":
    FILE_PATH = "data/features/features_normalized.csv"
    
    analyze_distribution_shift(FILE_PATH)
    print_shift_explanations()