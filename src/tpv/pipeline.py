"""Pipeline module responsible for the data workflow."""

import json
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
        Returns:
            float: Test set prediction score.
        """
        extractor = Extract(self._data[experiment_type], ratio=0.2)
        training, test, self._csp = extractor.training_features(1, 2, n)
        self._mlp = self._train(training, n, epochs)
        score = self._rating(self._mlp, test)
        print("SCORE ON UNSEEN DATA", score)
        return score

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
        Returns:
            float: Cross-Validation mean score.
        """
        extractor = Extract(self._data[experiment_type], ratio=0)
        scores = []
        for train, valid in extractor.cross_validation_iterator(1, 2, n):
            print(f"\nFOLD {len(scores)}")
            scores.append(self._rating(self._train(train, n, epochs), valid))
        print("\n")
        for i, score in enumerate(scores):
            print(f"SCORE FOLD {i}: {score}")
        score = np.mean(scores)
        print("CROSS VALIDATION MEAN SCORE", score)
        return score

    def _train(self: Self, training: tuple, n: int, epochs: int) -> MLP:
        """Produce a trained mlp.

        Args:
            training (tuple): truth and training data.
            n (int): number of features per class for training (default: 2).
            epochs (int): number of epochs to run.
        Returns:
            MLP: trained mlp model.
        """
        with open(self._mlp_settings, "r") as file:
            settings = json.loads(file.read())
        settings["layers"][0]["dimension"][1] = 2 * n + 1
        mlp = MLP.loadd(settings)
        shape = (training[1].shape[0], 1)
        data = np.concat([training[1], np.ones(shape)], axis=1)
        for i in range(epochs):
            for j, _ in enumerate(mlp.update(training[0], data)):
                print(f"\r\tEPOCH {i} iteration {j}", end=" ")
        mlp.postprocess = [(Processor.revonehot, ([[1, 0], [0, 1]],))]
        return mlp

    def _rating(self: Self, mlp: MLP, test: tuple) -> float:
        """"""
        eval = mlp.eval(test[1])
        return np.einsum("ij,ij->", eval, test[0]) / len(eval)

    def evaluate(self: Self, input: ndarray) -> ndarray:
        """"""
        pass
