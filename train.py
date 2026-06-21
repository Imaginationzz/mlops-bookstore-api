"""
MLOps Example: Train a House Price Prediction Model
This script trains a simple ML model and saves it for deployment
"""

import pickle
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

print("=" * 60)
print("MLOps Example: Training ML Model")
print("=" * 60)

# Step 1: Load dataset
print("\n[1/5] Loading dataset...")
iris = load_iris()
X = iris.data
y = iris.target
print(f"Dataset loaded: {X.shape[0]} samples, {X.shape[1]} features")
print(f"Classes: {iris.target_names}")

# Step 2: Split data
print("\n[2/5] Splitting data into train/test...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Training set: {X_train.shape[0]} samples")
print(f"Test set: {X_test.shape[0]} samples")

# Step 3: Train model
print("\n[3/5] Training Random Forest model...")
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42,
    n_jobs=-1
)
model.fit(X_train, y_train)
print("✓ Model trained successfully")

# Step 4: Evaluate model
print("\n[4/5] Evaluating model...")
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Test Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=iris.target_names))

# Step 5: Save model
print("\n[5/5] Saving model...")
model_path = "model.pkl"
joblib.dump(model, model_path)
print(f"✓ Model saved to: {model_path}")

# Also save feature names for API
feature_info = {
    "feature_names": iris.feature_names,
    "target_names": iris.target_names.tolist(),
    "n_features": X.shape[1]
}
with open("feature_info.pkl", "w") as f:
    import json
    json.dump(feature_info, open("feature_info.json", "w"))

print("\n" + "=" * 60)
print("✓ Training complete! Model ready for deployment")
print("=" * 60)
