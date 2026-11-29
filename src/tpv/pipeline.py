"""Pipeline module responsible for the data workflow."""

from pathlib import Path
from typing import Self

import numpy as np
from alfux.mlp import MLP, Processor
from numpy import ndarray
from tpv.load import Load
from tpv.extract import Extract


class Pipeline:
    """Pipeline class used for training and prediction workflows."""

    def __init__(self: Self, subject_id: int, root: str = "./data") -> None:
        """Initialize the pipeline.

        Args:
            subject_id (int): id of the subject.
            root (str): data directory (default: ./data).
        """
        self._data = Load(subject_id, root)
        self._mlp_settings = Path(__file__).parent / "mlp.json"
        self._csp = None
        self._mlp = None

    def train(
        self: Self, experiment_type: str, n: int = 2, epochs: int = 5
    ) -> None:
        """Train MLP to classify the experiment events.

        Args:
            experiment_type (str): Type of experiment among the following:
            \tLEFT_RIGHT_OPENED
            \tLEFT_RIGHT_CLOSED
            \tUP_DOWN_OPENED
            \tUP_DOWN_CLOSED
            n (int): number of features per class for training (default: 2).
            epochs (int): number of training passes (default: 5).
        """
        extractor = Extract(self._data[experiment_type])
        training, test, self._csp = extractor.training_features(1, 2, n)
        self._mlp = self._training(training, test, epochs)
        print("SCORE ON UNSEEN DATA", self._rating(self._mlp, test))

    def cross_validation(
        self: Self, experiment_type: str, n: int = 2, epochs: int = 5
    ) -> None:
        """Cross-training for parameter validation.

        Args:
            experiment_type (str): Type of experiment among the following:
            \tLEFT_RIGHT_OPENED
            \tLEFT_RIGHT_CLOSED
            \tUP_DOWN_OPENED
            \tUP_DOWN_CLOSED
            n (int): number of features per class for training (default: 2).
            epochs (int): number of training passes per fold (default: 5).
        """
        extractor = Extract(self._data[experiment_type])
        scores = [
            self._rating(self._training(train, epochs), valid)
            for train, valid in extractor.cross_validation_iterator(1, 2, n)
        ]
        for i, score in enumerate(scores):
            print(f"SCORE FOLD {i}: {score}")

    def _training(self: Self, training: tuple, epochs: int) -> MLP:
        """Produce a trained mlp.

        Args:
            training (tuple): truth and training data.
            epochs (int): number of epochs to run.
        Returns:
            MLP: trained mlp model.
        """
        mlp = MLP.loadf(self._mlp_settings)
        for i in range(epochs):
            print("EPOCH", i)
            for j, _ in enumerate(mlp.update(training[0], training[1])):
                print("\r\titeration", j, end="")
        mlp.postprocess = ?
        return mlp

    def _rating(self: Self, mlp: MLP, test: tuple) -> float:
        """"""
        eval = mlp.eval(test[1])
        return np.einsum("ij,ij->", eval, test[0]) / len(eval)

    def evaluate(self: Self, input: ndarray) -> ndarray:
        """"""
        pass
