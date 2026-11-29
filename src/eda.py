import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Project directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Load dataset
DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "Credit Card Defaulter Prediction (1).csv"
)

df = pd.read_csv(DATA_PATH)

# Clean column names
df.columns = df.columns.str.strip()

# Convert target variable
df["default"] = df["default"].map({"N": 0, "Y": 1})

# Create folder to save graphs
OUTPUT_DIR = os.path.join(BASE_DIR, "reports", "eda")
os.makedirs(OUTPUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid")

# 1. Default Distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="default")
plt.title("Credit Card Default Distribution")
plt.xlabel("Default (0 = No, 1 = Yes)")
plt.ylabel("Number of Customers")
plt.savefig(os.path.join(OUTPUT_DIR, "default_distribution.png"))
plt.close()

# 2. Age Distribution
plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="AGE", bins=30, kde=True)
plt.title("Customer Age Distribution")
plt.xlabel("Age")
plt.ylabel("Frequency")
plt.savefig(os.path.join(OUTPUT_DIR, "age_distribution.png"))
plt.close()

# 3. Credit Limit vs Default
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="default", y="LIMIT_BAL")
plt.title("Credit Limit vs Default Status")
plt.xlabel("Default (0 = No, 1 = Yes)")
plt.ylabel("Credit Limit")
plt.savefig(os.path.join(OUTPUT_DIR, "credit_limit_default.png"))
plt.close()

# 4. Correlation Heatmap
plt.figure(figsize=(16, 12))

correlation = df.drop(columns=["ID"]).corr(numeric_only=True)

sns.heatmap(
    correlation,
    cmap="coolwarm",
    center=0
)

plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "correlation_heatmap.png"))
plt.close()

print("EDA completed successfully!")
print("Graphs saved inside:", OUTPUT_DIR)