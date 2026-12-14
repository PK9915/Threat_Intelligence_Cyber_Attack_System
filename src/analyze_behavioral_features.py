import os
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# ============================================================
# ANALYZE BEHAVIORAL FEATURES
# Project: Threat Intelligence-Based Cyber Attack Detection
# and Behavioral Analysis System
# ============================================================

# Paths
DATA_FILE = "data/model_ready/model_dataset.csv"
OUTPUT_DIR = "05_Experiments_Results"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# 1. Behavioral feature list
# ============================================================

behavioral_features = [
    "Fwd_Bwd_Packet_Ratio",
    "Fwd_Bwd_Byte_Ratio",
    "Packet_Size_Ratio",
    "Packet_Rate_Imbalance",
    "Byte_Rate_Imbalance",
    "TCP_Flag_Count",
    "Activity_Ratio",
    "Flow_Packet_Intensity",
    "Flow_Byte_Intensity"
]

print("=" * 70)
print("BEHAVIORAL FEATURE ANALYSIS")
print("=" * 70)

# ============================================================
# 2. Load dataset
# ============================================================

print("\nLoading dataset...")

df = pd.read_csv(DATA_FILE)

print("Dataset loaded successfully.")
print("Rows:", len(df))
print("Columns:", len(df.columns))

# ============================================================
# 3. Check behavioral features
# ============================================================

print("\nChecking behavioral features...")

available_features = []

for feature in behavioral_features:
    if feature in df.columns:
        available_features.append(feature)
        print("[OK]", feature)
    else:
        print("[MISSING]", feature)

print("\nBehavioral features available:", len(available_features))

if len(available_features) == 0:
    print("\nERROR: No behavioral features were found.")
    exit()

# ============================================================
# 4. Identify label column
# ============================================================

possible_labels = [
    "Label",
    "label",
    "Attack",
    "attack",
    "Target",
    "target"
]

label_column = None

for column in possible_labels:
    if column in df.columns:
        label_column = column
        break

if label_column is None:
    print("\nERROR: Could not find the target/label column.")
    print("Available columns:")
    print(df.columns.tolist())
    exit()

print("\nTarget column:", label_column)

# ============================================================
# 5. Basic statistical analysis
# ============================================================

print("\n" + "=" * 70)
print("BASIC STATISTICS")
print("=" * 70)

stats = df[available_features].describe().T

stats_file = os.path.join(
    OUTPUT_DIR,
    "behavioral_feature_statistics.csv"
)

stats.to_csv(stats_file)

print("\nStatistics saved to:")
print(stats_file)

print("\nFeature statistics:")
print(stats[["mean", "std", "min", "max"]])

# ============================================================
# 6. Missing-value analysis
# ============================================================

print("\n" + "=" * 70)
print("MISSING VALUE ANALYSIS")
print("=" * 70)

missing_values = df[available_features].isnull().sum()

for feature, count in missing_values.items():
    print(feature, ":", count)

missing_file = os.path.join(
    OUTPUT_DIR,
    "behavioral_feature_missing_values.csv"
)

missing_values.to_csv(
    missing_file,
    header=["Missing_Values"]
)

# ============================================================
# 7. Correlation analysis
# ============================================================

print("\n" + "=" * 70)
print("CORRELATION ANALYSIS")
print("=" * 70)

correlation = df[available_features].corr()

correlation_file = os.path.join(
    OUTPUT_DIR,
    "behavioral_feature_correlation.csv"
)

correlation.to_csv(correlation_file)

print("\nCorrelation matrix saved to:")
print(correlation_file)

# ============================================================
# 8. Prepare data for behavioral-only model
# ============================================================

print("\n" + "=" * 70)
print("BEHAVIORAL-ONLY MODEL")
print("=" * 70)

X = df[available_features].copy()
y = df[label_column].copy()

# Replace infinite values
X = X.replace([np.inf, -np.inf], np.nan)

# Fill missing values using median
X = X.fillna(X.median(numeric_only=True))

# Convert label to numeric if necessary
if y.dtype == "object":
    labels = y.unique()

    label_mapping = {
        label: index
        for index, label in enumerate(labels)
    }

    y = y.map(label_mapping)

    print("\nLabel mapping:")
    for label, number in label_mapping.items():
        print(label, "->", number)

# ============================================================
# 9. Train/test split
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# ============================================================
# 10. Train Random Forest using ONLY behavioral features
# ============================================================

print("\nTraining behavioral-only Random Forest...")

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)

model.fit(X_train, y_train)

# ============================================================
# 11. Predictions
# ============================================================

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)
recall = recall_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)
f1 = f1_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

print("\nBEHAVIORAL-ONLY RESULTS")
print("-" * 40)
print("Accuracy :", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall   :", round(recall, 4))
print("F1 Score :", round(f1, 4))

# ============================================================
# 12. Feature importance
# ============================================================

print("\n" + "=" * 70)
print("BEHAVIORAL FEATURE IMPORTANCE")
print("=" * 70)

importance = pd.DataFrame({
    "Feature": available_features,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

importance_file = os.path.join(
    OUTPUT_DIR,
    "behavioral_feature_importance.csv"
)

importance.to_csv(
    importance_file,
    index=False
)

print("\nFeature importance:")
print(importance.to_string(index=False))

print("\nFeature importance saved to:")
print(importance_file)

# ============================================================
# 13. Save model results
# ============================================================

results = pd.DataFrame({
    "Model": ["Behavioral-Only Random Forest"],
    "Features": [len(available_features)],
    "Accuracy": [accuracy],
    "Precision": [precision],
    "Recall": [recall],
    "F1_Score": [f1]
})

results_file = os.path.join(
    OUTPUT_DIR,
    "behavioral_only_results.csv"
)

results.to_csv(
    results_file,
    index=False
)

# ============================================================
# 14. Final summary
# ============================================================

print("\n" + "=" * 70)
print("ANALYSIS COMPLETED")
print("=" * 70)

print("\nGenerated files:")

print("1.", stats_file)
print("2.", missing_file)
print("3.", correlation_file)
print("4.", importance_file)
print("5.", results_file)

print("\nBehavioral-only F1 Score:", round(f1, 4))

print("\nNext step:")
print("Compare these results with the existing baseline and")
print("behavioral models before modifying any features.")

print("\n" + "=" * 70)