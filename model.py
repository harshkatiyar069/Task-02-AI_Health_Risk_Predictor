import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("Dataset/health_data.csv")

# Understand dataset
print("\nDataset Preview")
print(data.head())

print("\nDataset Information")
print(data.info())

# Features and target
X = data.drop("risk", axis=1)
y = data["risk"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Classification Algorithm
model = RandomForestClassifier()

# Train model
model.fit(X_train, y_train)

# Test model
prediction = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, prediction)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

def predict_health(age, weight, bp, sugar, exercise, smoking):

    result = model.predict([
        [age, weight, bp, sugar, exercise, smoking]
    ])

    return result[0]