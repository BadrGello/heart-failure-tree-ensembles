import numpy as np

from classes.trees import DecisionTree


class Bagging:
    def __init__(self, n_trees=5, max_depth=None, min_samples_split=2, random_state=None):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.random_state = random_state
        self.trees = []

    def generate_sample(self, X, y, rng):
        n_samples = X.shape[0]
        indices = rng.choice(n_samples, size=n_samples, replace=True)
        return X[indices], y[indices]

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)

        self.trees = []
        rng = np.random.default_rng(self.random_state)

        for _ in range(self.n_trees):
            X_sample, y_sample = self.generate_sample(X, y, rng)
            tree = DecisionTree(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
            )
            tree.fit(X_sample, y_sample)
            self.trees.append(tree)

        return self

    def predict(self, X):
        if not self.trees:
            raise ValueError("Bagging model is not fitted. Call fit before predict.")

        X = np.asarray(X)
        all_preds = np.array([tree.predict(X) for tree in self.trees])

        # Majority vote per sample across all trees.
        majority_preds = []
        for sample_preds in all_preds.T:
            labels, counts = np.unique(sample_preds, return_counts=True)
            majority_preds.append(labels[np.argmax(counts)])

        return np.asarray(majority_preds)
