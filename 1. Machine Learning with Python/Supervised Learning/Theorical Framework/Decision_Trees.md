# Decision Trees in Machine Learning 🌳

Decision Trees are a fundamental **Supervised Learning** algorithm. Unlike linear models that find a single line or plane, Decision Trees partition the data by learning a hierarchical series of "if/else" questions. This structure makes them highly intuitive and easy to interpret.

They can be used for both **Classification** (predicting a category) and **Regression** (predicting a number).

**When to use them:**
* When you need a model that is easy to explain to non-technical stakeholders.
* For problems with complex, non-linear relationships between features.
* As the building block for more powerful models like Random Forest.

---

## 1. How it Works: A Flowchart of Questions

Think of a Decision Tree as an automated flowchart. The algorithm learns the best questions to ask in order to split the data into the purest possible groups.



### Key Terminology
* **Root Node:** The starting point of the tree, which represents the entire dataset.
* **Internal Node:** A node that represents a "test" or a question about a specific feature (e.g., "Is `RM` < 6.5?"). It splits into further branches.
* **Leaf Node (or Terminal Node):** The final node that represents the outcome or prediction. It does not split any further.

### The Learning Process: Finding the Best Splits
How does the tree decide which question to ask? It looks for the feature and the threshold that leads to the "best" split. A "best" split is one that results in child nodes that are more **homogeneous** (or "pure") than the parent node.

To measure this, it uses metrics like:
* **Gini Impurity:** Measures the probability of misclassifying a randomly chosen element if it were randomly labeled according to the distribution of labels in the node. A Gini score of 0 is perfect purity (all samples belong to one class).
* **Entropy:** A measure of disorder or uncertainty. The algorithm tries to perform splits that **reduce entropy** the most.

The algorithm greedily chooses the split that results in the highest "Information Gain" (the biggest reduction in impurity) at each step.

---

## 2. Pros and Cons

### Advantages
* **Highly Interpretable:** You can literally visualize and follow the logic of the model from the root to the leaf.
* **Handles Non-linear Data:** Can capture complex relationships that linear models miss.
* **No Feature Scaling Required:** The decision-making process is based on thresholds, not distances, so scaling features (like with `StandardScaler`) is not necessary.

### Disadvantages
* **Prone to Overfitting:** This is the biggest weakness. If you don't limit its growth, the tree can create a unique path for every single sample in the training data. It essentially "memorizes" the training set and fails to generalize to new, unseen data.

---

## 3. Combating Overfitting: Pruning

To prevent the tree from memorizing the training data, we must control its complexity. This process is called **pruning**. The most common way to do this is by setting a **`max_depth`**. By limiting how many "levels" of questions the tree can ask, we force it to learn more general patterns.

---

## 4. Practical Example with `scikit-learn`

Let's build a classifier for the breast cancer dataset. We will see the effect of overfitting and how pruning helps.

```python
# Import libraries
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn import tree
import matplotlib.pyplot as plt

# --- 1. Load and Prepare Data ---
cancer = load_breast_cancer()
X = cancer.data
y = cancer.target
feature_names = cancer.feature_names
target_names = cancer.target_names

# Split into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- 2. Train an Overfit Model ---
# By default, max_depth is None, so the tree will grow as much as it can.
tree_overfit = DecisionTreeClassifier(random_state=42)
tree_overfit.fit(X_train, y_train)

# Check the accuracy scores
print("--- Overfit Decision Tree ---")
# The training score will likely be 1.0 (100%), which is a red flag for overfitting.
print(f"Accuracy on Training Set: {tree_overfit.score(X_train, y_train):.4f}")
print(f"Accuracy on Test Set:     {tree_overfit.score(X_test, y_test):.4f}")

# --- 3. Train a Pruned (Regularized) Model ---
# Let's limit the depth to prevent it from memorizing the data.
tree_pruned = DecisionTreeClassifier(max_depth=4, random_state=42)
tree_pruned.fit(X_train, y_train)

# Check the accuracy scores again
print("\n--- Pruned Decision Tree (max_depth=4) ---")
# The training score is lower, but the test score is often better and more reliable.
print(f"Accuracy on Training Set: {tree_pruned.score(X_train, y_train):.4f}")
print(f"Accuracy on Test Set:     {tree_pruned.score(X_test, y_test):.4f}")

# --- 4. Visualize the Pruned Tree ---
# This is the best part of Decision Trees! We can see the logic.
print("\nVisualizing the pruned tree...")
plt.figure(figsize=(20, 12))
tree.plot_tree(tree_pruned,
               feature_names=feature_names,
               class_names=target_names,
               filled=True, # Color the nodes by class
               rounded=True)
plt.title("Pruned Decision Tree Visualization (max_depth=4)")
plt.show()
```
