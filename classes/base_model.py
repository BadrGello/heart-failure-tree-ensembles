from abc import ABC, abstractmethod

class BaseModel(ABC):

    @abstractmethod
    def fit(self, X, y, sample_weights=None):
        pass

    @abstractmethod
    def predict(self, X):
        pass