# ============================================================
# 📦 IMPORT LIBRARY
# ============================================================
import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================
# ⚙️ SETTING
# ============================================================
np.random.seed(42)

# ============================================================
# 📥 LOAD DATASET
# ============================================================
def load_data():
    """
    Load Diabetes dataset and save raw version
    """
    print("📂 Loading Diabetes dataset...")

    # Path dataset mentah (naik satu folder dari preprocessing)
    base_dir = os.path.dirname(os.path.dirname(__file__))
    raw_path = os.path.join(base_dir, "diabetes_raw", "diabetes.csv")

    df = pd.read_csv(raw_path)

    # Pisahkan fitur dan target
    X = df.drop(columns=['Outcome'])
    y = df['Outcome']

    print(f"Dataset shape: {df.shape}")
    print(f"Jumlah kelas (Outcome): {y.nunique()}")
    return X, y, df


# ============================================================
# 🔍 CEK MISSING VALUE
# ============================================================
def check_missing_values(X):
    print("\n🔍 Checking for missing values...")
    missing = X.isnull().sum()
    print(missing)
    return missing


# ============================================================
# ⚠️ DETEKSI OUTLIER
# ============================================================
def detect_outliers(X):
    print("\n⚠️ Detecting outliers (IQR method)...")
    outliers = {}
    for col in X.columns:
        Q1 = X[col].quantile(0.25)
        Q3 = X[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        outliers[col] = X[(X[col] < lower) | (X[col] > upper)].shape[0]
    print(outliers)
    return outliers


# ============================================================
# ⚖️ STANDARDISASI
# ============================================================
def standardize_features(X):
    print("\n⚖️ Standardizing features...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns)
    print("📊 Statistik setelah standardisasi:")
    print(X_scaled_df.describe().loc[['mean', 'std']].round(2))
    return X_scaled_df, scaler


# ============================================================
# ✂️ SPLIT DATA TRAIN & TEST
# ============================================================
def prepare_train_test_split(X_scaled, y):
    print("\n✂️ Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")
    return X_train, X_test, y_train, y_test


# ============================================================
# 💾 SIMPAN DATA HASIL
# ============================================================
def save_preprocessed_data(X_scaled, y):
    base_dir = os.path.dirname(__file__)
    output_dir = os.path.join(base_dir, "diabetes_preprocessing")
    os.makedirs(output_dir, exist_ok=True)

    cleaned_df = pd.concat([X_scaled, y.reset_index(drop=True)], axis=1)
    output_path = os.path.join(output_dir, "diabetes_preprocessing.csv")
    cleaned_df.to_csv(output_path, index=False)

    print(f"\n✅ Preprocessed data saved to: {output_path}")
    return output_path


# ============================================================
# 📊 VISUALISASI
# ============================================================
def generate_visualization(X, y):
    base_dir = os.path.dirname(__file__)
    vis_dir = os.path.join(base_dir, "visualizations")
    os.makedirs(vis_dir, exist_ok=True)

    df_vis = pd.concat([X, y], axis=1)

    # Heatmap korelasi
    plt.figure(figsize=(10, 8))
    sns.heatmap(df_vis.corr(), annot=True, cmap='coolwarm')
    plt.title('Feature Correlation Heatmap')
    heatmap_path = os.path.join(vis_dir, "correlation_heatmap.png")
    plt.savefig(heatmap_path)
    plt.close()

    print(f"📈 Visualizations saved to: {vis_dir}")
    return vis_dir


# ============================================================
# 🚀 MAIN PIPELINE
# ============================================================
def main():
    print("🚀 Starting Diabetes Preprocessing Pipeline...\n")

    X, y, df = load_data()
    check_missing_values(X)
    detect_outliers(X)
    X_scaled, scaler = standardize_features(X)
    X_train, X_test, y_train, y_test = prepare_train_test_split(X_scaled, y)
    output_path = save_preprocessed_data(X_scaled, y)
    vis_dir = generate_visualization(X, y)

    print("\n🎯 Preprocessing completed successfully!")
    print(f"Preprocessed data: {output_path}")
    print(f"Visualizations: {vis_dir}")


if __name__ == "__main__":
    main()
