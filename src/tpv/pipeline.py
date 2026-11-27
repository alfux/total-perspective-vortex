"""Pipeline module responsible for the data workflow."""

from typing import Self

from alfux.mlp import MLP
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
        self._last_mlp = None

    def train(self: Self, experiment_type: str) -> MLP:
        """Train MLP to classify the experiment events.

        Args:
            experiment_type (str): Type of experiment among the following:
            \tLEFT_RIGHT_OPENED
            \tLEFT_RIGHT_CLOSED
            \tUP_DOWN_OPENED
            \tUP_DOWN_CLOSED
        Returns:
            MLP: The trained model.
        """
        extractor = Extract(self._data[experiment_type])
