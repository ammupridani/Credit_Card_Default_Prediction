import joblib
from pathlib import Path
from sklearn.pipeline import Pipeline

from prediction_pipeline import CreditCardFeatureEncoder


# Project folders
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "model"

# Load the saved model and feature columns
model = joblib.load(MODEL_DIR / "optimized_random_forest_model.pkl")
feature_columns = joblib.load(MODEL_DIR / "feature_columns.pkl")

# Build the complete ML pipeline
credit_card_pipeline = Pipeline([
    ("preprocessing", CreditCardFeatureEncoder(feature_columns)),
    ("classifier", model)
])

# Save the pipeline
output_path = MODEL_DIR / "credit_card_default_pipeline.pkl"

joblib.dump(credit_card_pipeline, output_path)

print("Complete ML pipeline created successfully!")
print("Saved at:", output_path)
print("Number of features:", len(feature_columns))