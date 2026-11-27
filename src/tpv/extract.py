"""Extract module."""

from typing import Self, Generator

import mne
import numpy as np
from mne.io.edf.edf import RawEDF
from numpy import ndarray

from tpv.csp import CSP


class Extract:
    """Filtering class used to process eeg signals in the pipeline."""

    def __init__(self: Self, data: list[RawEDF]) -> None:
        """Extract class for EEG signals.

        Args:
            data (list[RawEDF]): list of an experiment's RawEDF signals
        """
        filtered = [d.filter(8, 30) for d in data]
        events = [mne.events_from_annotations(f) for f in filtered]
        frame = np.min(np.concat([r.annotations.duration for r in filtered]))
        epoch_sets = [
            mne.Epochs(raw, events[0], events[1], 0, frame, baseline=None)
            for raw, events in zip(filtered, events)
        ]
        self._t = [
            np.array([e for eps in epoch_sets for e in eps["T0"].get_data()]),
            np.array([e for eps in epoch_sets for e in eps["T1"].get_data()]),
            np.array([e for eps in epoch_sets for e in eps["T2"].get_data()])
        ]

    def training_features(
        self: Self, i: int, j: int, n: int = 2, ratio: float = 1
    ) -> tuple:
        """Extract features to generate a training set and a CSP object.

        Args:
            i (int): First class set.
            j (int): Second class set.
            n (int): Number of features.
            ratio (float): Proportion of the training data (default 1).
        Returns:
            tuple: ((truth, training), (truth, validation), CSP object)
        """
        csp = CSP(self._t[i], self._t[j], n)
        training_a = csp.feature(self._t[i])
        training_b = csp.feature(self._t[j])
        training = self._onehot_and_shuffle(training_a, training_b)
        training_size = int(len(training[1]) * np.clip(ratio, 0, 1))
        training = (training[0][:training_size], training[1][:training_size])
        validation = (training[0][training_size:], training[1][training_size:])
        return (training, validation, csp)

    def cross_validation_iterator(
        self: Self, i: int, j: int, n: int = 2, ratio: float = 0.8
    ) -> Generator:
        """Iterator for a cross-validation training.

        Args:
            i (int): First class set.
            j (int): Second class set.
            n (int): Number of features.
            ratio (foat): Proportion of the training data (default 0.8).
        Yields:
            tuple: ((truth, training), (truth, validation))
        """
        max_cuts = np.min([len(self._t[i]), len(self._t[j])])
        cuts = np.min([int(1 / (1 - np.clip(ratio, 0, 0.99))), max_cuts])
        a = self._split(self._t[i], cuts)
        b = self._split(self._t[j], cuts)
        for k in range(cuts):
            training_a = np.concat([a[l] for l in range(cuts) if l != k])
            training_b = np.concat([b[l] for l in range(cuts) if l != k])
            validation_a = np.array(a[k])
            validation_b = np.array(b[k])
            csp = CSP(training_a, training_b, n)
            training_a = csp.feature(training_a)
            training_b = csp.feature(training_b)
            training = self._onehot_and_shuffle(training_a, training_b)
            validation_a = csp.feature(validation_a)
            validation_b = csp.feature(validation_b)
            validation = self._onehot_and_shuffle(validation_a, validation_b)
            yield (training, validation)

    @staticmethod
    def _split(array: list, cuts: int) -> list:
        """Cut a list in a number of sublists.

        Args:
            array (list): the list to cut.
            cuts (int): number of cuts.
        Returns:
            list: array of sub lists.
        """
        size = len(array) // cuts
        remain = len(array) % cuts
        split = [array[i: i + size] for i in range(cuts)]
        for i in range(remain):
            split[i].append(array[i - remain])
        return split

    @staticmethod
    def _onehot_and_shuffle(a: ndarray, b: ndarray) -> tuple:
        """Create onehot encoded list associated with a and b and shuffle.

        Args:
            a (ndarray): first class features.
            b (ndarray): second class features.
        Returns:
            tuple: (shuffled onehot, shuffled features)
        """
        concat = np.concat([a, b])
        onehot = np.array([[1, 0]] * len(a) + [[0, 1]] * len(b))
        shuffle = np.random.default_rng().permutation(len(concat))
        return (onehot[shuffle], concat[shuffle])
