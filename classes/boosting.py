import numpy as np

from classes.base_model import BaseModel
from classes.trees import DecisionTree


class Boosting(BaseModel):
    """
    AdaBoost classifier (binary classification only).
    Iteratively trains weak learners (shallow decision trees) weighted
    by the difficulty of each sample.
    """

    def __init__(self, n_estimators=25, max_depth=1, min_samples_split=2, learning_rate=1.0):
        """
        Parameters
        ----------
        n_estimators : int
            Maximum number of boosting rounds.
        max_depth : int
            Maximum depth of each weak learner tree.
        min_samples_split : int
            Minimum samples required to split a node.
        learning_rate : float
            Scales each estimator's contribution (shrinkage).
        """
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.learning_rate = learning_rate

        self.estimators = []
        self.model_weights = []
        self.estimator_errors = []
        self.classes_ = None

    def fit(self, X, y, sample_weights=None):
        """Train AdaBoost on binary classification labels in y."""
        X = np.asarray(X)
        y = np.asarray(y)
        y_pm = self._validate_and_prepare_labels(y)

        n_samples = X.shape[0]
        sample_weights = np.ones(n_samples) / n_samples

        self.estimators = []
        self.model_weights = []
        self.estimator_errors = []

        for _ in range(self.n_estimators):
            tree = DecisionTree(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                task="classification",
            )
            tree.fit(X, y, sample_weights=sample_weights)

            preds = tree.predict(X)
            preds_pm = self._to_pm_one_predictions(preds)
            error = self._weighted_error(y_pm, preds_pm, sample_weights)

            # Stop if the learner is no better than random guessing
            if error >= 0.5:
                break

            alpha = self._compute_alpha(error)

            # AdaBoost reweighting: increase weights on misclassified samples
            sample_weights *= np.exp(-alpha * y_pm * preds_pm)
            sample_weights /= sample_weights.sum()

            self.estimators.append(tree)
            self.model_weights.append(alpha)
            self.estimator_errors.append(error)

            # Perfect learner — no need to continue
            if error <= 1e-12:
                break

        return self

    def predict(self, X):
        """Return class predictions by aggregating weighted estimator votes."""
        if not self.estimators:
            raise ValueError("Boosting model is not fitted. Call fit before predict.")

        X = np.asarray(X)
        scores = np.zeros(X.shape[0], dtype=float)

        for alpha, estimator in zip(self.model_weights, self.estimators):
            preds_pm = self._to_pm_one_predictions(estimator.predict(X))
            scores += alpha * preds_pm

        preds_pm = np.where(scores >= 0, 1, -1)
        return np.where(preds_pm == -1, self.classes_[0], self.classes_[1])

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _validate_and_prepare_labels(self, y):
        """Validate binary labels and remap to {-1, +1}."""
        classes = np.unique(y)
        if len(classes) != 2:
            raise ValueError("Boosting currently supports binary classification only.")
        self.classes_ = classes
        return np.where(y == classes[0], -1, 1)

    def _to_pm_one_predictions(self, preds):
        """Convert class predictions back to {-1, +1} representation."""
        return np.where(preds == self.classes_[0], -1, 1)

    def _weighted_error(self, y_true_pm, y_pred_pm, sample_weights):
        """Compute total weight of misclassified samples."""
        incorrect = (y_true_pm != y_pred_pm).astype(float)
        return (sample_weights * incorrect).sum()

    def _compute_alpha(self, error):
        """Compute the estimator weight (alpha) from its weighted error."""
        eps = 1e-12
        error = np.clip(error, eps, 1 - eps)
        return 0.5 * self.learning_rate * np.log((1 - error) / error)
