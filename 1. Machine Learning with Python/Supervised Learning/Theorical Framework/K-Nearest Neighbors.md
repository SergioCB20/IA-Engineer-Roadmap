# K-Nearest Neighbors (KNN)

**K-Nearest Neighbors (KNN)** is a simple yet powerful **Supervised Learning** algorithm. Unlike most other models, KNN is an "instance-based" or "lazy" learner.

**What does "lazy" mean?**
It doesn't "learn" a function from the training data. There is no real "training" phase where it calculates coefficients (like Regression) or builds rules (like Decision Trees).

It simply **memorizes the entire training dataset**.

**When to use it:**
* For simple classification (and regression) problems.
* When model interpretability isn't critical, but you need a decent prediction quickly.
* As a good "baseline model" to compare more complex models against.

---

## 1. How it Works

The name says it all: "K-Nearest Neighbors."

### For Prediction (Classification):
When you provide a new, unseen data point to be classified, the KNN algorithm:

1.  **Measures Distance:** It calculates the distance (e.g., Euclidean distance) from this new point to **every single point** in the memorized training set.
2.  **Finds Neighbors:** It identifies the **K** closest training points to the new point (the "K neighbors"). You, the user, choose the value of `K` (e.g., 5).
3.  **Takes a Vote:** It holds a majority vote among those K neighbors. If `K=5` and 3 neighbors are "Class A" and 2 are "Class B," the new point is predicted as **"Class A"**.



---

## 2. The Key Hyperparameter: 'K'

The choice of `K` (the number of neighbors) directly impacts the model:

* **Small `K` (e.g., K=1):** The model is very sensitive to noise. It will fit the training data perfectly but is highly prone to **Overfitting** (High Variance).
* **Large `K` (e.g., K=50):** The model will be very "smooth" and generalized. It may fail to capture local patterns and is prone to **Underfitting** (High Bias).

Finding the best `K` is part of hyperparameter tuning.

---

## 3. The Most Important Requirement: Feature Scaling!

This is the most critical part of using KNN.

Because the algorithm is **entirely based on distance**, it is extremely sensitive to the scale of your features.

**Example:**
Imagine you have 2 features: `age` (range 18-80) and `has_children` (range 0-1).
If you measure the distance, the `age` (a large number) will completely dominate the calculation, and the `has_children` feature will be practically ignored.

**Solution:** You **MUST** **scale your data** before using KNN. The most common method is using `StandardScaler` from `scikit-learn`, which standardizes each feature to have a mean of 0 and a standard deviation of 1.

---

## 4. Pros and Cons

### Advantages
* Simple to understand and implement.
* Makes no assumptions about the data's distribution.
* Can work well on non-linear problems.

### Disadvantages
* **Slow at prediction:** It must compute distances to *all* training points for *every* new prediction. This is bad for very large datasets.
* **Requires feature scaling:** This is a mandatory pre-processing step.
* **"Curse of Dimensionality":** It becomes less effective as the number of features (dimensions) increases, because the concept of "distance" becomes less meaningful.

---

## 5. Practical Lab with `scikit-learn`

Now we'll build a KNN classifier, paying close attention to data scaling using a `Pipeline`.
```python
# Import libraries
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline # This is a key tool!
from sklearn.metrics import accuracy_score, classification_report

# --- 1. Load and Prepare Data ---
# We'll use the same breast cancer dataset
cancer = load_breast_cancer()
X = cancer.data
y = cancer.target

# Split into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- 2. Create the Pipeline ---
# A pipeline chains steps together.
# Here, the steps are: 1. Scale the data, 2. Train the KNN model
# This is the correct way to apply scaling, as it prevents "data leakage"
# (i.e., it learns the scaling parameters *only* from the training data)

# Let's start with K=5
k_value = 5

pipeline_knn = Pipeline([
    ('scaler', StandardScaler()),                  # Step 1: Scale the data
    ('knn', KNeighborsClassifier(n_neighbors=k_value)) # Step 2: Define the KNN model
])

# --- 3. Train the Pipeline ---
# When you call .fit(), the pipeline runs the scaler on X_train,
# then fits the 'knn' model on the scaled X_train.
pipeline_knn.fit(X_train, y_train)

# --- 4. Evaluate the Model ---
# When you call .predict(), the pipeline automatically
# scales the X_test data (using the scaler from training)
# and then makes predictions.
y_pred = pipeline_knn.predict(X_test)

knn_accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred, target_names=cancer.target_names)

print(f"--- KNN Model Evaluation (K={k_value}) ---")
print(f"Accuracy: {knn_accuracy:.4f}\n")
print("Classification Report:")
print(report)

# --- 5. Bonus: Find the best K value ---
# We can loop to see how K affects our accuracy
k_range = range(1, 16)
accuracies = []

for k in k_range:
    # Re-create the pipeline for each k
    pipe = Pipeline([('scaler', StandardScaler()), ('knn', KNeighborsClassifier(n_neighbors=k))])
    pipe.fit(X_train, y_train)
    accuracies.append(pipe.score(X_test, y_test))

# Plot the results
import matplotlib.pyplot as plt
plt.figure(figsize=(10, 6))
plt.plot(k_range, accuracies, marker='o')
plt.title('KNN Accuracy for different values of K')
plt.xlabel('K (Number of Neighbors)')
plt.ylabel('Test Set Accuracy')
plt.xticks(k_range)
plt.grid(True)
plt.show()

# Find the K with the best accuracy
best_k = k_range[np.argmax(accuracies)]
print(f"The best accuracy was {max(accuracies):.4f} at K={best_k}")
```