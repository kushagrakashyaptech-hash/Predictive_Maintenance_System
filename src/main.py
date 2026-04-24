import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
df = pd.read_excel(r"C:\Users\HP\OneDrive\Desktop\Predictive_Maintenance_System\dataset\machine_sensor_data.xlsx")
print("First 5 Rows:")
print(df.head())

# --------------------------------
# EDA Section
# --------------------------------

print("\nFailure Count:")
print(df['Failure'].value_counts())

# Plot 1: Failure Distribution
df['Failure'].value_counts().plot(
    kind='bar',
    figsize=(8,5),
    title="Machine Failure Distribution"
)
plt.xlabel("Failure (0 = No, 1 = Yes)")
plt.ylabel("Count")
plt.tight_layout()
plt.show()

# Plot 2: Temperature vs Failure
plt.figure(figsize=(8,5))
plt.scatter(df['Temperature'], df['Failure'])
plt.title("Temperature vs Failure")
plt.xlabel("Temperature")
plt.ylabel("Failure")
plt.tight_layout()
plt.show()

# --------------------------------
# Machine Learning Section
# --------------------------------

X = df[['Temperature', 'Vibration', 'Pressure',
        'RPM', 'Humidity', 'Load']]

y = df['Failure']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Results
print("\nModel Accuracy:")
print(accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

#python src/main.py 