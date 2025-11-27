# Support Vector Machines (SVM)

**Support Vector Machines (SVMs)** are a powerful and versatile **Supervised Learning** algorithm used for both classification and regression (though they are most famous for classification).

SVMs are known for their high performance, especially on complex, high-dimensional datasets.

**When to use it:**
* For classification problems with many features (high-dimensional space).
* When you need a highly accurate model and interpretability is not the top priority.
* For problems that are not linearly separable.

---

## 1. The Core Idea: The Widest Street

Imagine your data points for two classes on a 2D graph. Your goal is to draw a line that separates them.
* A **Decision Tree** draws a series of boxy, axis-aligned lines.
* **Logistic Regression** finds *a* line that separates them.
* **SVM** finds the **best** line.

"Best" means the line that is **farthest away from the nearest point of *each* class**.



### Key Terminology
* **Hyperplane:** This is the name for the decision boundary (the "line" in 2D, a "plane" in 3D, and a "hyperplane" in 4D+).
* **Margin:** This is the "street" between the two classes. SVM's goal is to **maximize this margin**. A wider margin means the model is more confident and more likely to generalize well.
* **Support Vectors:** These are the data points that are *on the edge* of the margin. They are the "support pillars" holding up the street. They are the **only data points that matter**; if you move any other data point, the hyperplane won't change.

---

## 2. The Kernel Trick: Handling Non-Linear Data

This is the most powerful feature of SVMs. What if your data isn't separable by a straight line (e.g., one class is in a circle inside the other class)?



This is where the **Kernel Trick** comes in. A kernel is a mathematical function that takes your low-dimensional data and projects it into a **higher dimension** where it *is* linearly separable.

Imagine your "circle within a circle" data in 2D. You can't draw a line. But if you add a 3rd dimension (like $z = x^2 + y^2$), the data becomes a 3D parabola, and you *can* separate it with a simple plane.

### Common Kernels:
* **`kernel='linear'`:** For data that is already linearly separable.
* **`kernel='poly'`:** For polynomial boundaries.
* **`kernel='rbf'` (Radial Basis Function):** The default and most popular choice. It's incredibly flexible and can create complex, non-linear boundaries.

---

## 3. Key Hyperparameters
* **`C` (Regularization):** This parameter controls the "width" of the street versus misclassifying points.
    * **Small `C`:** A *wide* margin. The model is more "soft" and will tolerate some misclassifications. (Good for preventing overfitting).
    * **Large `C`:** A *narrow* margin. The model tries *very* hard to classify every single training point correctly. (Can lead to overfitting).
* **`gamma` (for 'rbf' kernel):** Defines how much influence a single training example has. A *small* gamma means a "far" influence, a *large* gamma means a "close" influence.

**Note:** Like KNN, SVMs are **highly sensitive to feature scaling**. You **must** use a `StandardScaler`.

---

## 4. Practical Lab with `scikit-learn`
```
python
# Import libraries
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC # "Support Vector Classification"
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

# --- 1. Load and Prepare Data ---
cancer = load_breast_cancer()
X = cancer.data
y = cancer.target
target_names = cancer.target_names

# Split into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- 2. Create the Pipeline ---
# SVM is very sensitive to feature scales, so StandardScaler is essential.
pipeline_svm = Pipeline([
    ('scaler', StandardScaler()),       # Step 1: Scale the data
    ('svm', SVC(kernel='rbf', C=1.0, gamma='auto', random_state=42)) # Step 2: SVM model
])

# --- 3. Train the Pipeline ---
pipeline_svm.fit(X_train, y_train)

# --- 4. Evaluate the Model ---
y_pred = pipeline_svm.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred, target_names=target_names)

print(f"--- SVM Evaluation (RBF Kernel) ---")
print(f"Accuracy: {accuracy:.4f}\n")
print("Classification Report:")
print(report)

# --- 5. Bonus: Compare with a Linear Kernel ---
# Let's see what happens if we force a linear boundary
pipeline_svm_linear = Pipeline([
    ('scaler', StandardScaler()),
    ('svm', SVC(kernel='linear', random_state=42)) # Changed kernel to 'linear'
])

# Train and evaluate the linear SVM
pipeline_svm_linear.fit(X_train, y_train)
y_pred_linear = pipeline_svm_linear.predict(X_test)
accuracy_linear = accuracy_score(y_test, y_pred_linear)

print(f"\n--- SVM Evaluation (Linear Kernel) ---")
print(f"Accuracy: {accuracy_linear:.4f}")
print("\n(On this dataset, the RBF kernel and Linear kernel give similar results, \
but for more complex data, RBF is usually more powerful.)")
```