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

    def _fit(self, X, y, sample_weights, depth=0):
        n, d = X.shape