"""Extract module."""

from typing import Self, Generator

import mne
import numpy as np
from mne.io.edf.edf import RawEDF
from numpy import ndarray

from tpv.csp import CSP


class Extract:
    """Filtering class used to process eeg signals in the pipeline."""

    def __init__(self: Self, data: list[RawEDF], ratio: float = 0.2) -> None:
        """Extract class for EEG signals.

        Args:
            data (list[RawEDF]): list of an experiment's RawEDF signals.
            ratio (float): Proportion of the test data (default 0.2).
        """
        filtered = [d.filter(7, 30) for d in data]
        events = [mne.events_from_annotations(f) for f in filtered]
        frame = np.min(np.concat([r.annotations.duration for r in filtered]))
        epoch_sets = [
            mne.Epochs(raw, events[0], events[1], 0, frame, baseline=None)
            for raw, events in zip(filtered, events)
        ]
        t0 = np.array([e for eps in epoch_sets for e in eps["T0"].get_data()])
        t1 = np.array([e for eps in epoch_sets for e in eps["T1"].get_data()])
        t2 = np.array([e for eps in epoch_sets for e in eps["T2"].get_data()])
        t0_size = int(ratio * len(t0))
        t1_size = int(ratio * len(t1))
        t2_size = int(ratio * len(t2))
        self._t = [t0[t0_size:], t1[t1_size:], t2[t2_size:]]
        self._v = [t0[:t0_size], t1[:t1_size], t2[:t2_size]]

    def training_features(self: Self, i: int, j: int, n: int = 2) -> tuple:
        """Extract features to generate, training, test and a CSP object.

        Args:
            i (int): First class set.
            j (int): Second class set.
            n (int): Number of features.
        Returns:
            tuple: ((target, training), (target, test), CSP object)
        """
        csp = CSP(self._t[i], self._t[j], n)
        return (
            self._csp_shuffled_format(self._t[i], self._t[j], csp),
            self._csp_shuffled_format(self._v[i], self._v[j], csp),
            csp
        )

    def cross_validation_iterator(
        self: Self, i: int, j: int, n: int = 2, folds: int = 5
    ) -> Generator:
        """Iterator for a cross-validation training.

        Args:
            i (int): First class set.
            j (int): Second class set.
            n (int): Number of features.
            folds (int): Number of folds (default: 5).
        Yields:
            tuple: ((target, training), (target, validation))
        """
        class_a, class_b = self._shuffle(self._t[i]), self._shuffle(self._t[j])
        l_a, l_b = len(class_a) // folds, len(class_b) // folds
        for k in range(folds):
            train_a = np.concat((class_a[:k * l_a], class_a[(k + 1) * l_a:]))
            train_b = np.concat((class_b[:k * l_b], class_b[(k + 1) * l_b:]))
            valid_a = class_a[k * l_a: (k + 1) * l_a]
            valid_b = class_b[k * l_b: (k + 1) * l_b]
            csp = CSP(train_a, train_b, n)
            yield (
                self._csp_shuffled_format(train_a, train_b, csp),
                self._csp_shuffled_format(valid_a, valid_b, csp)
            )

    def assert_extract(self: Self) -> bool:
        """Test validity of the extract csp features.

        Raise an AssertionError if failed.
        """
        CSP(self._t[0], self._t[1]).assert_csp()
        CSP(self._t[0], self._t[2]).assert_csp()
        CSP(self._t[1], self._t[2]).assert_csp()

    @staticmethod
    def _csp_shuffled_format(a: ndarray, b: ndarray, csp: CSP) -> tuple:
        """Create shuffled target and features ndarrays from two epoch sets.

        Args:
            a: class A.
            b: class B.
            csp (CSP): CSP object for data transformation.
        Returns:
            ndarray: (target, features).
        """
        feat_a = np.concat((np.zeros((len(a), 1)), csp.transform(a)), axis=1)
        feat_b = np.concat((np.ones((len(b), 1)), csp.transform(b)), axis=1)
        features = Extract._shuffle(np.concat((feat_a, feat_b)))
        return (Extract._onehot(features[:, 0]), features[:, 1:])

    @staticmethod
    def _shuffle(array: list) -> list:
        """Shuffle a list

        Args:
            array (list): list to shuffle.
        Returns:
            list: shuffled list.
        """
        return np.random.default_rng().permutation(array)

    @staticmethod
    def _onehot(array: ndarray) -> ndarray:
        """Create onehot encoded list associated with a and b and shuffle.

        Args:
            a (ndarray): first class features.
            b (ndarray): second class features.
        Returns:
            tuple: (shuffled onehot, shuffled features)
        """
        uniques, indices = np.unique_inverse(array)
        return np.eye(len(uniques))[indices]
