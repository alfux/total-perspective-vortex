"""Common Spatial Pattern module for brainwave deep learning."""

from typing import Self

import numpy as np
from numpy import ndarray

from tpv.diagonalize import Diagonalize


class CSP:
    """Common Spatial Pattern class for EEG signals."""

    _EPSILON = 1e-12

    def __init__(
            self: Self, a: ndarray, b: ndarray, filter_range: int = 2
    ) -> None:
        """Initialize the object with two signals sets.

        Args:
            a (ndarray): First dataset (n_epochs, n_channels, n_times).
            b (ndarray): Second dataset (n_epochs, n_channels, n_times).
            pick (tuple): Number of (top, bottom) filters to keep.
        """

# ADAPTER POUR AVOIR FIT
    def fit(self: Self, epochs: ndarray, labels: ndarray) -> Self:
        """"""
        self._a, self._b = a, b
        a = a - a.mean(axis=-1, keepdims=True)
        a = a @ a.transpose(0, 2, 1) / (a.shape[-1] - 1)
        self._cova = a.mean(axis=0)
        b = b - b.mean(axis=-1, keepdims=True)
        b = b @ b.transpose(0, 2, 1) / (b.shape[-1] - 1)
        self._covb = b.mean(axis=0)
        cov = Diagonalize(self._cova + self._covb)
        whitening = np.diag(cov.dia.diagonal() ** -0.5) @ cov.dia_basis.T
        diag = Diagonalize(whitening @ self._cova @ whitening.T)
        self._eigenvalues = diag.dia.diagonal()
        indices = np.argsort(self._eigenvalues)[::-1]
        self._eigenvalues = self._eigenvalues[indices]
        self._projection = diag.dia_basis[:, indices].T @ whitening
        self._set_filter_range(filter_range)

    def transform(self: Self, signal: ndarray) -> ndarray:
        """Transform signals into features.

        Args:
            signal (ndarray): signal or array of signales.
        Returns:
            ndarry: transformed features.
        """
        filtered = self.filter(signal)
        features = np.var(filtered, axis=-1, ddof=1)
        return np.log(
            np.maximum(features, self._EPSILON)
            / np.maximum(features.sum(), self._EPSILON)
        )

    def filter(self: Self, signal: ndarray) -> ndarray:
        """Filter signals with the projection matrix and the selection range.

        Args:
            signal (ndarra): signal or array of signals.
        Returns:
            ndarray: filtered signal.
        """
        return self._filtered_projection @ signal

    def assert_csp(self: Self) -> bool:
        """Test validity of the CSP algorithm with given data.

        Raise an AssertionError if failed.
        """
        np.testing.assert_allclose(
            self._projection @ (self._cova + self._covb) @ self._projection.T,
            np.eye(self._cova.shape[0]),
            atol=1e-8
        )
        np.testing.assert_allclose(
            self._projection @ self._cova @ self._projection.T,
            np.diag(self._eigenvalues),
            atol=1e-8
        )
        return True

    def _set_filter_range(self: Self, filter_range: int) -> None:
        """Set spatial filters range.

        Args:
            n (int): Number of channels to pick from top and from bottom.
        """
        if filter_range <= 0:
            raise ValueError(f"filter range can't be negative: {filter_range}")
        if filter_range <= self._projection.shape[0] // 2:
            self._filtered_projection = np.concat([
                self._projection[:filter_range],
                self._projection[-filter_range:]
            ])
        else:
            self._filtered_projection = self._projection
