# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load dataset
df = pd.read_csv("auto-mpg.csv")

# Preview
print("Dataset Preview:")
print(df.head())

# Clean column names
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# Convert horsepower to numeric if needed
df["horsepower"] = pd.to_numeric(df["horsepower"], errors="coerce")

# Drop missing values
df.dropna(inplace=True)

# Select only safe existing columns
X = df[['cylinders', 'displacement', 'horsepower', 'weight', 'acceleration']]

# Target
y = df['mpg']

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluation
print("\nModel Evaluation:")
print("MAE:", mean_absolute_error(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
print("R2 Score:", r2_score(y_test, y_pred))

# Custom prediction
new_car = [[4, 140, 90, 2500, 15]]
prediction = model.predict(new_car)
print("\nPredicted Fuel Efficiency (MPG):", prediction[0])

# Plot
plt.scatter(y_test, y_pred)
plt.xlabel("Actual MPG")
plt.ylabel("Predicted MPG")
plt.title("Actual vs Predicted MPG")
plt.show()