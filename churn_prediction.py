# Customer Churn Prediction using Machine Learning

# 1. Import required libraries
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report


# 2. Load the dataset
# Make sure your CSV file is in the same folder or update the path
data = pd.read_csv("churn.csv")

print("First 5 rows of dataset:")
print(data.head())


# 3. Drop customer ID column (not useful for prediction)
if 'customerID' in data.columns:
    data.drop('customerID', axis=1, inplace=True)


# 4. Handle missing values
# Convert TotalCharges to numeric (some values may be spaces)
if 'TotalCharges' in data.columns:
    data['TotalCharges'] = pd.to_numeric(data['TotalCharges'], errors='coerce')
    data['TotalCharges'].fillna(data['TotalCharges'].median(), inplace=True)


# 5. Encode categorical variables
label_encoder = LabelEncoder()

for column in data.select_dtypes(include=['object']).columns:
    data[column] = label_encoder.fit_transform(data[column])


# 6. Split features and target
X = data.drop('Churn', axis=1)
y = data['Churn']


# 7. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# 8. Train Logistic Regression model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)


# 9. Make predictions
y_pred = model.predict(X_test)


# 10. Evaluate the model
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy)
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
 