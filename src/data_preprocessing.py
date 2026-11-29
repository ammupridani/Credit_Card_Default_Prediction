import pandas as pd
import os

# 1. Load the dataset
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(BASE_DIR, "data", "Credit Card Defaulter Prediction (1).csv")

df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")

# 2. Display basic information
print("\nDataset Shape:")
print(df.shape)

print("\nFirst 5 Rows:")
print(df.head())

# 3. Clean column names
df.columns = df.columns.str.strip()

# 4. Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# 5. Check duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# 6. Remove duplicate records
df = df.drop_duplicates()

# 7. Separate features and target
df["default"] = df["default"].map({"N": 0, "Y": 1})

X = df.drop(["default", "ID"], axis=1)
y = df["default"]
print("\nSEX values:", sorted(X["SEX"].unique()))
print("EDUCATION values:", sorted(X["EDUCATION"].unique()))
print("MARRIAGE values:", sorted(X["MARRIAGE"].unique()))

# 8. Encode categorical variables
X = pd.get_dummies(
    X,
    columns=["SEX", "EDUCATION", "MARRIAGE"],
    drop_first=True
)

print("\nPreprocessing completed!")
print("Features shape:", X.shape)
print("Target shape:", y.shape)
print("\nTarget distribution:")
print(y.value_counts())