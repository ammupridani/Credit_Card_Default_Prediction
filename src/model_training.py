import pandas as pd
import os
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# 1. Set project directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 2. Load dataset
DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "Credit Card Defaulter Prediction (1).csv"
)

df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

# 3. Clean column names
df.columns = df.columns.str.strip()

# 4. Remove duplicate records
df = df.drop_duplicates()

# 5. Convert target variable
df["default"] = df["default"].map({"N": 0, "Y": 1})

# 6. Separate input features and target
X = df.drop(["default", "ID"], axis=1)
y = df["default"]
print("\nSEX values:", sorted(X["SEX"].unique()))
print("EDUCATION values:", sorted(X["EDUCATION"].unique()))
print("MARRIAGE values:", sorted(X["MARRIAGE"].unique()))

print("\nOriginal categorical values:")
print("SEX:", df["SEX"].unique())
print("EDUCATION:", df["EDUCATION"].unique())
print("MARRIAGE:", df["MARRIAGE"].unique())

print("\nSEX values:", sorted(df["SEX"].unique()))
print("EDUCATION values:", sorted(df["EDUCATION"].unique()))
print("MARRIAGE values:", sorted(df["MARRIAGE"].unique()))

# 7. Encode categorical variables
X = pd.get_dummies(
    X,
    columns=["SEX", "EDUCATION", "MARRIAGE"],
    drop_first=True
)

print("\nPreprocessing completed!")
print("Features shape:", X.shape)
print("Target shape:", y.shape)

# 8. Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nDataset split completed!")
print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

# 9. Scale the features
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nFeature scaling completed!")

# 10. Initialize machine learning models
models = {
    "Logistic Regression": LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=42
    ),

    "Support Vector Machine": SVC(
        class_weight="balanced"
    ),

    "Naive Bayes": GaussianNB()
}

print("\nMachine learning models initialized!")

# 11. Store model evaluation results
results = []

print("\nStarting model training...")

# 12. Train and evaluate each model

for name, model in models.items():

    print(f"\nTraining {name}...")

    # Use scaled data for Logistic Regression and SVM
    if name in ["Logistic Regression", "Support Vector Machine"]:
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)

    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

    print(f"{name} training completed!")
    
    # 13. Compare model performance

results_df = pd.DataFrame(results)

print("\n========== MODEL PERFORMANCE COMPARISON ==========")
print(results_df.to_string(index=False))
# 15. Generate confusion matrices and classification reports

for name, model in models.items():

    print(f"\n========== {name} ==========")

    if name in ["Logistic Regression", "Support Vector Machine"]:
        y_pred = model.predict(X_test_scaled)
    else:
        y_pred = model.predict(X_test)

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

# 14. Save trained models and supporting files

MODEL_DIR = os.path.join(BASE_DIR, "model")
os.makedirs(MODEL_DIR, exist_ok=True)

# Save all five trained models
joblib.dump(models, os.path.join(MODEL_DIR, "all_trained_models.pkl"))

# Save the scaler
joblib.dump(scaler, os.path.join(MODEL_DIR, "credit_card_scaler.pkl"))

# Save feature column names
joblib.dump(X.columns.tolist(), os.path.join(MODEL_DIR, "feature_columns.pkl"))

# Save model comparison results
results_df.to_csv(
    os.path.join(MODEL_DIR, "model_comparison.csv"),
    index=False
)

print("\nAll models and supporting files saved successfully!")

# 16. Save confusion matrix visualizations

CONFUSION_DIR = os.path.join(BASE_DIR, "reports", "confusion_matrices")
os.makedirs(CONFUSION_DIR, exist_ok=True)

for name, model in models.items():

    if name in ["Logistic Regression", "Support Vector Machine"]:
        y_pred = model.predict(X_test_scaled)
    else:
        y_pred = model.predict(X_test)

    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Default", "Default"],
        yticklabels=["No Default", "Default"]
    )

    plt.title(f"{name} - Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()

    filename = name.lower().replace(" ", "_") + "_confusion_matrix.png"

    plt.savefig(os.path.join(CONFUSION_DIR, filename))
    plt.close()

print("\nConfusion matrix graphs saved successfully!")
print("Location:", CONFUSION_DIR)


# 17. Random Forest Hyperparameter Tuning

print("\n========== RANDOM FOREST HYPERPARAMETER TUNING ==========")

rf = RandomForestClassifier(
    class_weight="balanced",
    random_state=42
)

param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [10, None],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2]
}

grid_search = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    scoring="f1",
    cv=3,
    n_jobs=-1,
    verbose=2
)

print("\nStarting GridSearchCV...")

grid_search.fit(X_train, y_train)

# Get the best model
best_rf_model = grid_search.best_estimator_

print("\nBest Parameters:")
print(grid_search.best_params_)

print("\nBest Cross-Validation F1 Score:")
print(grid_search.best_score_)

# Evaluate optimized model on test data
y_pred_optimized = best_rf_model.predict(X_test)

print("\nOptimized Random Forest Performance:")
print("Accuracy:", accuracy_score(y_test, y_pred_optimized))
print("Precision:", precision_score(y_test, y_pred_optimized, zero_division=0))
print("Recall:", recall_score(y_test, y_pred_optimized, zero_division=0))
print("F1 Score:", f1_score(y_test, y_pred_optimized, zero_division=0))

print("\nClassification Report:")
print(classification_report(y_test, y_pred_optimized))

# Save optimized model
joblib.dump(
    best_rf_model,
    os.path.join(MODEL_DIR, "optimized_random_forest_model.pkl")
)

print("\nOptimized Random Forest model saved successfully!")


# 18. Feature Importance Analysis

print("\n========== FEATURE IMPORTANCE ANALYSIS ==========")

feature_importance = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": best_rf_model.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 15 Important Features:")
print(feature_importance.head(15))

# Save feature importance results
feature_importance.to_csv(
    os.path.join(MODEL_DIR, "feature_importance.csv"),
    index=False
)

print("\nFeature importance saved successfully!")


# 19. Feature Selection

print("\n========== FEATURE SELECTION ==========")

# Select top 15 important features
selected_features = feature_importance.head(15)["Feature"].tolist()

print("\nSelected Features:")
print(selected_features)

# Create new training and testing datasets
X_train_selected = X_train[selected_features]
X_test_selected = X_test[selected_features]

# Train Random Forest using selected features
selected_rf_model = RandomForestClassifier(
    max_depth=10,
    min_samples_leaf=1,
    min_samples_split=5,
    n_estimators=100,
    class_weight="balanced",
    random_state=42
)

selected_rf_model.fit(X_train_selected, y_train)

# Make predictions
y_pred_selected = selected_rf_model.predict(X_test_selected)

# Evaluate selected model
print("\nFeature Selection Model Performance:")
print("Accuracy:", accuracy_score(y_test, y_pred_selected))
print("Precision:", precision_score(y_test, y_pred_selected, zero_division=0))
print("Recall:", recall_score(y_test, y_pred_selected, zero_division=0))
print("F1 Score:", f1_score(y_test, y_pred_selected, zero_division=0))

# Save selected features and model
joblib.dump(
    selected_features,
    os.path.join(MODEL_DIR, "selected_features.pkl")
)

joblib.dump(
    selected_rf_model,
    os.path.join(MODEL_DIR, "feature_selected_model.pkl")
)

print("\nFeature selection completed successfully!")


# 20. Overfitting and Underfitting Analysis

print("\n========== OVERFITTING AND UNDERFITTING ANALYSIS ==========")

# Training predictions
y_train_pred = best_rf_model.predict(X_train)

# Testing predictions
y_test_pred = best_rf_model.predict(X_test)

# Calculate F1 scores
train_f1 = f1_score(y_train, y_train_pred, zero_division=0)
test_f1 = f1_score(y_test, y_test_pred, zero_division=0)

print("\nTraining F1 Score:", train_f1)
print("Testing F1 Score:", test_f1)

print("\nF1 Score Difference:", train_f1 - test_f1)

if train_f1 - test_f1 > 0.10:
    print("Possible Overfitting Detected.")

elif test_f1 - train_f1 > 0.10:
    print("Possible Underfitting Detected.")

else:
    print("No major overfitting or underfitting gap detected.")