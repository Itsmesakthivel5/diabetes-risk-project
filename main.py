import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

print("Loading data...")
df = pd.read_csv("data/responses.csv")
print("Original shape:", df.shape)

# Clean data
df.columns = [col.strip() for col in df.columns]

df["Height (in cm)"] = pd.to_numeric(df["Height (in cm)"], errors="coerce")
df["Weight (in kg)"] = pd.to_numeric(df["Weight (in kg)"], errors="coerce")
df = df.dropna()

print("After cleaning:", df.shape)

# Feature engineering
df["BMI"] = df["Weight (in kg)"] / ((df["Height (in cm)"] / 100) ** 2)

# Encode categorical data
encoder = LabelEncoder()
for col in df.columns:
    if df[col].dtype == "object":
        df[col] = encoder.fit_transform(df[col])

# Define risk (screening logic)
df["risk"] = 0
df.loc[df["BMI"] > 25, "risk"] = 1
df.loc[df["BMI"] > 30, "risk"] = 2

# Plot distribution
df["risk"].value_counts().plot(kind="bar")
plt.title("Diabetes Risk Distribution")
plt.xlabel("Risk Level (0=Low, 1=Medium, 2=High)")
plt.ylabel("Count")
plt.show()

# Machine learning
X = df.drop("risk", axis=1)
y = df["risk"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

os.makedirs("model", exist_ok=True)
joblib.dump(model, "model/diabetes_model.pkl")
print("Model saved successfully")

# Sample prediction
sample = X.iloc[:1]
pred = model.predict(sample)
prob = model.predict_proba(sample)

risk_map = {0: "LOW", 1: "MEDIUM", 2: "HIGH"}
print("Sample Predicted Risk:", risk_map[pred[0]])
print("Probability:", prob)

print("PROJECT EXECUTED SUCCESSFULLY")
