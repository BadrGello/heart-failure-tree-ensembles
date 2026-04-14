import numpy as np

from classes.base_model import BaseModel
from classes.trees import DecisionTree


class Bagging(BaseModel):
    """
    Bootstrap Aggregation (Bagging) ensemble.
    Supports both classification (majority vote) and regression (mean prediction).
    """

    def __init__(self, n_trees=5, max_depth=None, min_samples_split=2,
                 task="classification", random_state=None):
        """
        Parameters
        ----------
        n_trees : int
            Number of bootstrap trees to train.
        max_depth : int or None
            Maximum depth of each individual tree.
        min_samples_split : int
            Minimum samples required to split a node.
        task : str
            "classification" (default) or "regression".
        random_state : int or None
            Seed for reproducibility.
        """
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.task = task
        self.random_state = random_state
        self.trees = []

    def fit(self, X, y, sample_weights=None):
        """Train n_trees decision trees on bootstrap samples of (X, y)."""
        X = np.asarray(X)
        y = np.asarray(y)

        self.trees = []
        rng = np.random.default_rng(self.random_state)

        for _ in range(self.n_trees):
            X_sample, y_sample = self._generate_sample(X, y, rng)
            tree = DecisionTree(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                task=self.task,
            )
            tree.fit(X_sample, y_sample)
            self.trees.append(tree)

        return self

    def predict(self, X):
        """
        Aggregate predictions from all trees.
        Classification → majority vote; Regression → mean prediction.
        """
        if not self.trees:
            raise ValueError("Bagging model is not fitted. Call fit before predict.")

        X = np.asarray(X)
        # Shape: (n_trees, n_samples)
        all_preds = np.array([tree.predict(X) for tree in self.trees])

        if self.task == "regression":
            return all_preds.mean(axis=0)

        # Majority vote per sample
        majority_preds = []
        for sample_preds in all_preds.T:
            labels, counts = np.unique(sample_preds, return_counts=True)
            majority_preds.append(labels[np.argmax(counts)])
        return np.asarray(majority_preds)

    def _generate_sample(self, X, y, rng):
        """Draw a bootstrap sample (with replacement) of the same size as X."""
        n_samples = X.shape[0]
        indices = rng.choice(n_samples, size=n_samples, replace=True)
        return X[indices], y[indices]


class RandomForest(Bagging):
    """
    Random Forest ensemble.
    Bagged decision trees with random feature selection at each node.
    """

    def __init__(self, n_trees=5, max_depth=None, min_samples_split=2,
                 task="classification", random_state=None, max_features=None):
        """
        Parameters
        ----------
        n_trees : int
            Number of bootstrap trees to train.
        max_depth : int or None
            Maximum depth of each individual tree.
        min_samples_split : int
            Minimum samples required to split a node.
        task : str
            "classification" (default) or "regression".
        random_state : int or None
            Seed for reproducibility.
        max_features : int, float, or None
            Number of features to consider at each split.
            If None: sqrt(n_features) for classification, n_features for regression.
            If float: fraction of n_features.
            If int: exact number of features.
        """
        super().__init__(n_trees, max_depth, min_samples_split, task, random_state)
        self.max_features = max_features

    def fit(self, X, y, sample_weights=None):
        """Train n_trees decision trees on bootstrap samples with random features at each split."""
        X = np.asarray(X)
        y = np.asarray(y)
        n_features = X.shape[1]

        self.trees = []
        rng = np.random.default_rng(self.random_state)

        # Determine max_features if not specified
        if self.max_features is None:
            max_features = int(np.sqrt(n_features)) if self.task == "classification" else n_features
        elif isinstance(self.max_features, float):
            max_features = max(1, int(self.max_features * n_features))
        else:
            max_features = self.max_features

        for _ in range(self.n_trees):
            X_sample, y_sample = self._generate_sample(X, y, rng)
            tree = DecisionTree(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                task=self.task,
                max_features=max_features,
                random_state=rng.integers(0, 2**31),
            )
            tree.fit(X_sample, y_sample)
            self.trees.append(tree)

        return self
