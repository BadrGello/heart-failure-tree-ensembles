# Implement a decision tree classifier from scratch. Use the Information Gain algorithm to split
# nodes.
# Hint: You can structure your tree as a recursive set of nodes. Each leaf will output a class
# prediction. Consider implementing a maximum depth or minimum samples split to prevent
# overfitting. Train your decision tree on the training set.


import numpy as np


class Node():
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value  # leaf

class DecisionTree():
    def __init__(self, max_depth=None, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.root = None


    def fit(self, X, y, sample_weights=None):
        if (sample_weights is None):
            # default weight
            sample_weights = np.ones(len(y)) / len(y)
        
        self.root = self._fit(X, y, sample_weights, 0)

    def predict(self, X):
        return np.array([self._traverse_tree(x, self.root) for x in X])

    def _fit(self, X, y, sample_weights, depth=0):
        n_samples, n_features = X.shape

        # stopping conditions
        if (self.max_depth is not None and depth >= self.max_depth) or n_samples < self.min_samples_split or len(np.unique(y)) == 1:
            leaf_value = self._weighted_majority(y, sample_weights)
            return Node(value=leaf_value)

        # find best split
        best_feature, best_thresh = self._best_split(X, y, sample_weights)

        if best_feature is None:
            return Node(value=self._weighted_majority(y, sample_weights))

        # split
        left_idx = X[:, best_feature] <= best_thresh
        right_idx = X[:, best_feature] > best_thresh

        left = self._fit(X[left_idx], y[left_idx], sample_weights[left_idx], depth + 1)
        right = self._fit(X[right_idx], y[right_idx], sample_weights[right_idx], depth + 1)

        return Node(best_feature, best_thresh, left, right)
    
    def _best_split(self, X, y, weights):
        best_gain = -1
        split_idx, split_thresh = None, None

        n_samples, n_features = X.shape
        parent_entropy = self._entropy(y, weights)

        for feature in range(n_features):
            thresholds = np.unique(X[:, feature])

            for thresh in thresholds:
                left_idx = X[:, feature] <= thresh
                right_idx = X[:, feature] > thresh

                if np.sum(left_idx) == 0 or np.sum(right_idx) == 0:
                    continue

                gain = self._information_gain(y, weights, left_idx, right_idx, parent_entropy)

                if gain > best_gain:
                    best_gain = gain
                    split_idx = feature
                    split_thresh = thresh

        return split_idx, split_thresh

    def _information_gain(self, y, weights, left_idx, right_idx, parent_entropy):
        w_left = np.sum(weights[left_idx])
        w_right = np.sum(weights[right_idx])
        w_total = w_left + w_right

        e_left = self._entropy(y[left_idx], weights[left_idx])
        e_right = self._entropy(y[right_idx], weights[right_idx])

        child_entropy = (w_left / w_total) * e_left + (w_right / w_total) * e_right

        return parent_entropy - child_entropy

    def _entropy(self, y, weights):
        total_weight = np.sum(weights)
        classes = np.unique(y)

        entropy = 0
        for c in classes:
            w_c = np.sum(weights[y == c])
            p = w_c / total_weight
            if p > 0:
                entropy -= p * np.log2(p)

        return entropy

    def _weighted_majority(self, y, weights):
        class_weights = {}
        for label, w in zip(y, weights):
            class_weights[label] = class_weights.get(label, 0) + w

        return max(class_weights, key=class_weights.get)

    def _traverse_tree(self, x, node):
        if node.value is not None:
            return node.value

        if x[node.feature] <= node.threshold:
            return self._traverse_tree(x, node.left)
        else:
            return self._traverse_tree(x, node.right)