import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Step 1: Load Dataset
df = pd.read_csv("../creditcard.csv")

# Step 2: Preprocessing
df.drop("Time", axis=1, inplace=True)
scaler = StandardScaler()
df["Amount"] = scaler.fit_transform(df[["Amount"]])

# Step 3: Train-Test Split
X = df.drop("Class", axis=1)
y = df["Class"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# =================================================================
# Improved Model 1 - Isolation Forest with adjusted contamination
# =================================================================
print("--- Training Isolation Forest ---")
fraud_rate = y_train.sum() / len(y_train)
print(f"Calculated fraud rate in training data: {fraud_rate:.4f}")

iso_forest = IsolationForest(contamination=fraud_rate, random_state=42)
iso_forest.fit(X_train)
y_pred_if = iso_forest.predict(X_test)
y_pred_if = np.where(y_pred_if == -1, 1, 0)  # Convert to 1=fraud, 0=normal

print("\n=== Isolation Forest Report ===")
print(classification_report(y_test, y_pred_if))

# Visualize the confusion matrix
cm_if = confusion_matrix(y_test, y_pred_if)
plt.figure(figsize=(8, 6))
sns.heatmap(cm_if, annot=True, fmt='d', cmap='Oranges', xticklabels=['Normal', 'Fraud'], yticklabels=['Normal', 'Fraud'])
plt.title("Isolation Forest Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.show()

# =================================================================
# Improved Model 2 - Logistic Regression with balanced class weight
# =================================================================
print("\n--- Training Logistic Regression ---")
log_model = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
log_model.fit(X_train, y_train)
y_pred_lr = log_model.predict(X_test)

print("\n=== Logistic Regression Report ===")
print(classification_report(y_test, y_pred_lr))

# Visualize the confusion matrix
cm_lr = confusion_matrix(y_test, y_pred_lr)
plt.figure(figsize=(8, 6))
sns.heatmap(cm_lr, annot=True, fmt='d', cmap='Blues', xticklabels=['Normal', 'Fraud'], yticklabels=['Normal', 'Fraud'])
plt.title("Logistic Regression Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.show()

# Step 6: Save Models (as before)
joblib.dump(log_model, "logistic_model.pkl")
joblib.dump(scaler, "scaler.pkl")
