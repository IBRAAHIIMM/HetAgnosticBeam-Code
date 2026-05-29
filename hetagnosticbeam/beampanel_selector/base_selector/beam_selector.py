from abc import ABC, abstractmethod


class BaseBeamSelector(ABC):
    """
    Abstract base class for beam selection methods.
    """

    @abstractmethod
    def fit(self, *args, **kwargs):
        """
        Fit the beam selection model to training data.
        """
        pass

    @abstractmethod
    def evaluate(self, *args, **kwargs):
        """
        Evaluate the beam selection performance on test data.
        """
        pass

    @abstractmethod
    def save(self, filepath, *args, **kwargs):
        """
        Save the fitted beam selection model to disk.
        """
        pass

    @abstractmethod
    def load(self, filepath, *args, **kwargs):
        """
        Load a fitted beam selection model from disk.
        """
        pass