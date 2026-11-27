"""Load class is used to load an EEG profile from a subject and a task."""

from pathlib import Path
from typing import Self, Generator

import mne
from mne.datasets import eegbci
from mne.io.edf.edf import RawEDF


class Load:
    """Load class's instances hold a subject experiments."""

    def __init__(self: Self, subject_id: int, root: str = "./data") -> None:
        """Load a subject's datas

        Args:
            subject_id (int): id of the subject.
            root (str): data directory (default: ./data)
        """
        self._subject = "S" + str(subject_id).zfill(3)
        self._directory = Path(root + "/" + self._subject)
        self._raw = {
            "IDLE_OPENED": list(self._load("R01")),
            "IDLE_CLOSED": list(self._load("R02")),
            "LEFT_RIGHT_OPENED": list(self._load("R03", "R07", "R11")),
            "LEFT_RIGHT_CLOSED": list(self._load("R04", "R08", "R12")),
            "UP_DOWN_OPENED": list(self._load("R05", "R09", "R13")),
            "UP_DOWN_CLOSED": list(self._load("R06", "R10", "R14")),
        }

    def __getitem__(self: Self, key: str) -> list[RawEDF]:
        """Select an experiment type.

        Args:
            key (str):
            ```
                IDLE_OPENED
                IDLE_CLOSED
                LEFT_RIGHT_OPENED
                LEFT_RIGHT_CLOSED
                UP_DOWN_OPENED
                UP_DOWN_CLOSED
            ```
        """
        return self._raw[key]

    def _load(self: Self, *experiments: list) -> Generator[RawEDF]:
        """Yield a subject experiment's data.

        Args:
            *experiments (str): experiments to laod (R01, R13, etc...)
        Yields:
            BaseRaw: raw edf object.
        """
        for exp in experiments:
            filename = self._subject + exp + ".edf"
            raw = mne.io.read_raw_edf(self._directory / filename)
            eegbci.standardize(raw)
            raw.set_montage("standard_1005")
            raw.pick("eeg")
            raw.load_data()
            yield raw
