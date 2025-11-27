# Linear Regression in Machine Learning

Linear Regression is one of the most fundamental and widely used **Supervised Learning** algorithms. Its objective is to predict a **continuous** output value (a number) based on one or more input variables (features).

The model assumes that the relationship between the input variables ($X$) and the output variable ($y$) is **linear**—meaning it can be represented by a straight line (in 2D) or a plane (in 3D+).

**When to use it:**

  * Predicting prices (e.g., a house's price).
  * Forecasting demand (e.g., how many products will be sold).
  * Predicting scores (e.g., a student's exam grade).

-----

## 1\. Types of Linear Regression

### A. Simple Linear Regression

This is the most basic version. It uses a **single input variable** ($x$) to predict the output variable ($y$).

The formula is the same equation for a line you learned in school:

$$y = \theta_1 x + \theta_0$$

  * $y$: The value we want to predict (the target).
  * $x$: The input value (the feature).
  * $\theta_1$: The **coefficient** (or slope). It indicates how much $y$ changes for each one-unit increase in $x$.
  * $\theta_0$: The **intercept**. It's the value of $y$ when $x$ is 0.

"Training" the model means finding the optimal values for $\theta_1$ and $\theta_0$ that draw the "line of best fit" for the data.

### B. Multiple Linear Regression

This is the more common form. It uses **multiple input variables** ($x_1, x_2, ..., x_n$) to predict the output variable ($y$).

The formula simply expands:

$$y = \theta_1 x_1 + \theta_2 x_2 + ... + \theta_n x_n + \theta_0$$

  * Each feature ($x_n$) has its own **coefficient** ($\theta_n$) that represents its "weight" or importance in the prediction.
  * The model learns the optimal "weight" for each feature to make the most accurate prediction.

-----

## 2\. How it "Learns" (Training)

The goal is to find the line that is as close as possible to all data points. To measure how "far" the line is, we use a **Cost Function**.

The most common cost function is the **Mean Squared Error (MSE)**:

1.  For each data point, calculate the difference (the "error") between the real value ($y$) and the value predicted by the line ($\hat{y}$).
2.  Square that error (to remove negative signs and penalize larger errors more).
3.  Calculate the average of all those squared errors.

"Training" is the process of finding the $\theta$ (coefficient) values that **minimize** the MSE.

-----

## 3\. How to Evaluate the Model

Once trained, how do we know if the model is any good?

  * **Mean Squared Error (MSE) / Root Mean Squared Error (RMSE):** Tells us, on average, how far our predictions are from the true values. A lower RMSE is better.
  * **R-squared (R² - Coefficient of Determination):** This is the most popular metric. It measures the **percentage of the variance** in the output variable that is "explained" by the model.
      * **R² = 1.0:** The model is perfect (explains 100% of the variance).
      * **R² = 0.6:** The model explains 60% of the variance.
      * **R² = 0.0:** The model is no better than just predicting the average $y$ value.

-----

## 4\. Practical Example with `scikit-learn`

This is a complete example of Multiple Linear Regression in Python.

```python
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# 1. Load the Data
# We'll use a built-in dataset about diabetes
diabetes = load_diabetes()
X = diabetes.data  # X contains the 10 features
y = diabetes.target # y is the disease progression (our target)

# 2. Split the Data
# We use 80% for training and 20% for testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Create and Train the Model
# Initialize the model object
model = LinearRegression()

# Train the model using our training data
model.fit(X_train, y_train)

# 4. Make Predictions
# Use the trained model to predict on the unseen test data
y_pred = model.predict(X_test)

# 5. Evaluate the Model
# We compare the predictions (y_pred) with the real values (y_test)

# See the coefficients (thetas) the model found
print("--- Coefficients ---")
for i, coef in enumerate(model.coef_):
    print(f"Feature {i}: {coef:.2f}")

print(f"\nIntercept: {model.intercept_:.2f}")

# Calculate the evaluation metrics
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\n--- Evaluation ---")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
print(f"R-squared (R²): {r2:.2f}")

# An R² of ~0.45 means the model explains ~45% of the variance.
# Not great, but it's a start!
```