import numpy as np

from classes.base_model import BaseModel


class Node:
    """A single node in the decision tree (internal or leaf)."""

    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature      # Feature index to split on (None for leaves)
        self.threshold = threshold  # Split threshold value (None for leaves)
        self.left = left            # Left subtree (samples <= threshold)
        self.right = right          # Right subtree (samples > threshold)
        self.value = value          # Leaf prediction value (None for internal nodes)

    @property
    def is_leaf(self):
        """Returns True if this node is a leaf node."""
        return self.value is not None


class DecisionTree(BaseModel):
    """
    Decision tree supporting both classification and regression.
    Uses weighted information gain (entropy) for classification and
    weighted variance reduction for regression to select splits.
    """

    def __init__(self, max_depth=None, min_samples_split=2, task="classification", max_features=None, random_state=None):
        """
        Parameters
        ----------
        max_depth : int or None
            Maximum tree depth. None means no limit.
        min_samples_split : int
            Minimum samples required to attempt a split.
        task : str
            "classification" (default) or "regression".
        max_features : int, float, or None
            Number of features to consider at each split.
            If None: all features (standard decision tree).
            If float: fraction of n_features.
            If int: exact number of features.
        random_state : int or None
            Seed for reproducibility.
        """
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.task = task
        self.max_features = max_features
        self.random_state = random_state
        self.rng = None
        self.root = None

    def fit(self, X, y, sample_weights=None):
        """Train the tree on feature matrix X and labels/values y."""
        X = np.asarray(X)
        y = np.asarray(y, dtype=float if self.task == "regression" else None)

        if sample_weights is None:
            sample_weights = np.ones(len(y)) / len(y)

        self.rng = np.random.default_rng(self.random_state)
        self.n_features = X.shape[1]
        self.root = self._fit(X, y, sample_weights, depth=0)
        return self

    def predict(self, X):
        """Predict labels or values for each row in X."""
        X = np.asarray(X)
        return np.array([self._traverse_tree(x, self.root) for x in X])

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _fit(self, X, y, sample_weights, depth):
        """Recursively build the tree; returns the root Node of this subtree."""
        n_samples, n_features = X.shape

        # Stopping conditions → make a leaf
        pure = (self.task == "classification" and len(np.unique(y)) == 1)
        too_small = n_samples < self.min_samples_split
        too_deep = self.max_depth is not None and depth >= self.max_depth

        if pure or too_small or too_deep:
            return Node(value=self._leaf_value(y, sample_weights))

        # Find the best feature / threshold to split on
        best_feature, best_thresh = self._best_split(X, y, sample_weights)

        if best_feature is None:
            # No informative split found
            return Node(value=self._leaf_value(y, sample_weights))

        left_idx = X[:, best_feature] <= best_thresh
        right_idx = ~left_idx

        left = self._fit(X[left_idx], y[left_idx], sample_weights[left_idx], depth + 1)
        right = self._fit(X[right_idx], y[right_idx], sample_weights[right_idx], depth + 1)

        return Node(best_feature, best_thresh, left, right)

    def _best_split(self, X, y, weights):
        """Return (feature_index, threshold) for the split with maximum gain."""
        best_gain = -np.inf
        split_idx, split_thresh = None, None

        n_samples, n_features = X.shape
        parent_score = self._impurity(y, weights)

        # Get random subset of features if max_features is specified
        if self.max_features is None:
            features_to_try = range(n_features)
        else:
            # Determine number of features
            if isinstance(self.max_features, float):
                n_try = max(1, int(self.max_features * n_features))
            else:
                n_try = self.max_features
            # Randomly select features at this split
            features_to_try = self.rng.choice(n_features, size=min(n_try, n_features), replace=False)

        for feature in features_to_try:
            sorted_vals = np.sort(np.unique(X[:, feature]))
            # Use midpoints between adjacent unique values as split candidates
            thresholds = (sorted_vals[:-1] + sorted_vals[1:]) / 2.0

            for thresh in thresholds:
                left_idx = X[:, feature] <= thresh
                right_idx = ~left_idx

                if left_idx.sum() == 0 or right_idx.sum() == 0:
                    continue

                gain = self._gain(y, weights, left_idx, right_idx, parent_score)

                if gain > best_gain:
                    best_gain = gain
                    split_idx = feature
                    split_thresh = thresh

        return split_idx, split_thresh

    def _gain(self, y, weights, left_idx, right_idx, parent_score):
        """Compute the weighted impurity gain of a proposed split."""
        w_left = weights[left_idx].sum()
        w_right = weights[right_idx].sum()
        w_total = w_left + w_right

        child_score = (
            (w_left / w_total) * self._impurity(y[left_idx], weights[left_idx])
            + (w_right / w_total) * self._impurity(y[right_idx], weights[right_idx])
        )

        return parent_score - child_score

    def _impurity(self, y, weights):
        """
        Weighted impurity of a node.
        Classification → entropy; Regression → weighted variance.
        """
        if self.task == "regression":
            return self._weighted_variance(y, weights)
        return self._entropy(y, weights)

    def _entropy(self, y, weights):
        """Weighted Shannon entropy over class labels."""
        total_weight = weights.sum()
        entropy = 0.0
        for c in np.unique(y):
            p = weights[y == c].sum() / total_weight
            if p > 0:
                entropy -= p * np.log2(p)
        return entropy

    def _weighted_variance(self, y, weights):
        """Weighted variance of continuous labels (used as regression impurity)."""
        total_weight = weights.sum()
        w_mean = (weights * y).sum() / total_weight
        return (weights * (y - w_mean) ** 2).sum() / total_weight

    def _leaf_value(self, y, weights):
        """Compute the leaf prediction: weighted majority (clf) or weighted mean (reg)."""
        if self.task == "regression":
            return (weights * y).sum() / weights.sum()
        return self._weighted_majority(y, weights)

    def _weighted_majority(self, y, weights):
        """Return the class with the highest total weight."""
        class_weights = {}
        for label, w in zip(y, weights):
            class_weights[label] = class_weights.get(label, 0.0) + w
        return max(class_weights, key=class_weights.get)

    def _traverse_tree(self, x, node):
        """Walk the tree for a single sample and return the leaf value."""
        if node.is_leaf:
            return node.value
        if x[node.feature] <= node.threshold:
            return self._traverse_tree(x, node.left)
        return self._traverse_tree(x, node.right)