import joblib
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "model"
DATA_DIR = BASE_DIR / "data"

# Load dataset
csv_files = list(DATA_DIR.glob("*.csv"))

if not csv_files:
    raise FileNotFoundError("No CSV dataset found inside the data folder.")

df = pd.read_csv(csv_files[0])
df.columns = df.columns.str.strip()

# Prepare target
y = df["default"].map({"N": 0, "Y": 1})

# Prepare raw input features
X = df.drop(columns=["default", "ID"], errors="ignore")

# Load original preprocessing and model artifacts
feature_columns = joblib.load(MODEL_DIR / "feature_columns.pkl")
original_model = joblib.load(MODEL_DIR / "optimized_random_forest_model.pkl")
pipeline = joblib.load(MODEL_DIR / "credit_card_default_pipeline.pkl")

# Use the same test split as model training
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Generate predictions
pipeline_predictions = pipeline.predict(X_test)

# Independently reproduce the original feature encoding
X_encoded = pd.get_dummies(
    X,
    columns=["SEX", "EDUCATION", "MARRIAGE"],
    drop_first=True
)

X_encoded = X_encoded.reindex(columns=feature_columns, fill_value=0)

X_test_encoded = X_encoded.loc[X_test.index]

original_predictions = original_model.predict(X_test_encoded)

# Compare predictions
matching = (pipeline_predictions == original_predictions).mean()

print("\nPIPELINE VALIDATION RESULTS")
print("---------------------------")
print("Test records:", len(X_test))
print("Pipeline accuracy:", accuracy_score(y_test, pipeline_predictions))
print("Original model accuracy:", accuracy_score(y_test, original_predictions))
print("Prediction agreement:", round(matching * 100, 2), "%")

if matching == 1.0:
    print("\nSUCCESS: Pipeline predictions match the original model!")
else:
    print("\nWARNING: Predictions differ. We need to investigate the encoding.")