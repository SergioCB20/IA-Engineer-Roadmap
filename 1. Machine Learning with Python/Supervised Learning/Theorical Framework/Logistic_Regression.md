# Logistic Regression in Machine Learning

**Logistic Regression** is a fundamental **Supervised Learning** algorithm. Despite its name, it is used for **Classification** tasks, not regression.

Its primary goal is to predict a **categorical** outcome (i.e., one of a limited number of classes), most commonly a **binary** outcome (e.g., "Yes/No", "1/0", "True/False").

**When to use it:**

  * Predicting if an email is "Spam" or "Not Spam".
  * Predicting if a bank transaction is "Fraudulent" or "Legitimate".
  * Predicting if a customer will "Churn" (leave) or "Stay".
  * **Your Tesis:** Predicting if a loan application should be "Approved" or "Denied".

-----

## 1\. How it Works: From Linear to Logistic

Logistic Regression is based on Linear Regression, but with an extra step.

### Step 1: The Linear Equation

It starts by calculating a "score" ($z$) just like Multiple Linear Regression. This score is a weighted sum of the input features.

$$z = \theta_1 x_1 + \theta_2 x_2 + ... + \theta_n x_n + \theta_0$$

This score $z$ can be any number (e.g., -10, 0.5, 8.2). A large positive score might suggest one class, and a large negative score might suggest the other.

### Step 2: The Sigmoid (Logistic) Function

We need to convert this score $z$ into a **probability** (a number between 0 and 1). To do this, we pass $z$ through the **Sigmoid Function**.

The function is:
$$\sigma(z) = \frac{1}{1 + e^{-z}}$$

This function "squashes" any input $z$:

  * If $z$ is very large (e.g., 10), $e^{-10}$ is tiny, so the result is $\approx 1$.
  * If $z$ is very small (e.g., -10), $e^{10}$ is huge, so the result is $\approx 0$.
  * If $z$ is 0, $e^0$ is 1, so the result is $1 / (1 + 1) = 0.5$.

The output, $\sigma(z)$, is the **predicted probability** that the sample belongs to "Class 1".

### Step 3: The Decision Boundary

The model uses a **threshold** (or "decision boundary"), typically 0.5, to make its final prediction.

  * If `predicted_probability >= 0.5`, the model predicts **Class 1** (e.g., "Approved").
  * If `predicted_probability < 0.5`, the model predicts **Class 0** (e.g., "Denied").

"Training" the model means finding the optimal $\theta$ (coefficient) values that position the Sigmoid curve to best separate the two classes.

-----

## 2\. How to Evaluate the Model

For classification, **Accuracy** (percent of correct predictions) is not always the best metric, especially if the classes are imbalanced (e.g., 99% "Not Fraud", 1% "Fraud").

A much better tool is the **Confusion Matrix**:

| | Predicted: NO | Predicted: YES |
| :--- | :--- | :--- |
| **Actual: NO** | True Negative (TN) | False Positive (FP) |
| **Actual: YES** | False Negative (FN) | True Positive (TP) |

From this matrix, we get more precise metrics:

  * **Accuracy:** $(TP + TN) / (All)$ - "What percentage of predictions were right?"
  * **Precision:** $TP / (TP + FP)$ - "Of all the times we *predicted* YES, what percentage were actually YES?" (Good for avoiding False Positives).
  * **Recall (Sensitivity):** $TP / (TP + FN)$ - "Of all the real YES cases, what percentage did we *find*?" (Good for avoiding False Negatives).
  * **F1-Score:** The harmonic mean of Precision and Recall. A good all-around metric.

**For your Tesis:** The "fairness" metrics you will study are often derived from comparing these (Precision, Recall, etc.) across different groups (e.g., "is the False Positive rate different for Group A vs. Group B?").

-----

## 3\. Practical Example with `scikit-learn`

Let's predict whether a tumor is "Malignant" (0) or "Benign" (1) from the Breast Cancer dataset.

```python
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 1. Load the Data
cancer = load_breast_cancer()
X = cancer.data
y = cancer.target # 0 = Malignant, 1 = Benign

# 2. Split the Data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Create a Pipeline
# It's highly recommended to scale data for Logistic Regression.
# A Pipeline applies the scaler before training the model.
pipe = Pipeline([
    ('scaler', StandardScaler()),              # Step 1: Scale features
    ('model', LogisticRegression(random_state=42)) # Step 2: Define model
])

# 4. Train the Model
# The pipeline scales X_train and then fits the model
pipe.fit(X_train, y_train)

# 5. Make Predictions
# The pipeline scales X_test and then makes predictions
y_pred = pipe.predict(X_test)

# 6. Evaluate the Model
accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred, target_names=cancer.target_names)

print("--- Logistic Regression Evaluation ---")
print(f"Accuracy: {accuracy:.4f}\n")

print("Confusion Matrix:")
print(cm)
print("\nClassification Report:")
print(report)

# 7. Predict Probabilities
# Let's see the probabilities for the first 5 test samples
# Column 0 = Prob. of Malignant, Column 1 = Prob. of Benign
probabilities = pipe.predict_proba(X_test[:5])
print(f"\nProbabilities for first 5 samples:\n {np.round(probabilities, 3)}")
```