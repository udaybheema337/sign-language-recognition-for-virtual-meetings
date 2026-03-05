import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

# Load dataset
df = pd.read_csv("dataset.csv")

# If label column is missing, force headers
if "label" not in df.columns:
    df.columns = [f"f{i}" for i in range(126)] + ["label"]

# Split features/labels
X = df.drop("label", axis=1)
y = df["label"]

# Train model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

print("✅ Model trained successfully!")
print("📊 Accuracy:", model.score(X_test, y_test))

# Save model
joblib.dump(model, "sign_model.pkl")
print("💾 Model saved as sign_model.pkl")
