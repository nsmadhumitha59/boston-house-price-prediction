# Import necessary libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.datasets import fetch_california_housing # Importing the California housing dataset

# Load dataset
housing = fetch_california_housing() # Loading the California housing dataset
data = pd.DataFrame(housing.data, columns=housing.feature_names)
data["PRICE"] = housing.target # Adding the target variable to the dataframe

# Display first five rows
print(data.head())

# Data Visualization
plt.figure(figsize=(10, 6))
sns.heatmap(data.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Feature Correlation Heatmap")
plt.show()

# Data Preprocessing
X = data.drop(columns=["PRICE"]) # Features
y = data["PRICE"] # Target variable

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Splitting the dataset
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Linear Regression Model
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)

# Ridge Regression Model
ridge_model = Ridge(alpha=1.0)
ridge_model.fit(X_train, y_train)

# Predictions
lr_predictions = lr_model.predict(X_test)
ridge_predictions = ridge_model.predict(X_test)

# Evaluation
def evaluate_model(y_true, y_pred, model_name):
    mse = mean_squared_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    print(f"{model_name} - MSE: {mse:.2f}, R-squared: {r2:.2f}")

evaluate_model(y_test, lr_predictions, "Linear Regression")
evaluate_model(y_test, ridge_predictions, "Ridge Regression")

# Visualization of Predictions
plt.figure(figsize=(10, 5))
plt.scatter(y_test, lr_predictions, label="Linear Regression", alpha=0.7)
plt.scatter(y_test, ridge_predictions, label="Ridge Regression", alpha=0.7, color="red")
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.legend()
plt.title("Actual vs Predicted Prices")
plt.show()