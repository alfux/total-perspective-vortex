import argparse as arg
import logging
import sys
from argparse import Namespace

import mne
from tpv.pipeline import Pipeline


def get_args(description: str = '') -> Namespace:
    """Manages program arguments.

    Args:
        description (str): is the program helper description.
    Returns:
        Namespace: The arguments.
    """
    av = arg.ArgumentParser(description=description)
    av.add_argument("--debug", action="store_true", help="Traceback mode.")
    return av.parse_args()


def main() -> int:
    """Test main.

    Returns:
        int: return status 0 (success) 1 (error).
    """
    try:
        av = get_args(main.__doc__)
        fmt = "%(asctime)s | %(levelname)s - %(message)s"
        if av.debug:
            logging.basicConfig(level=logging.DEBUG, format=fmt)
            mne.set_log_level("DEBUG")
        else:
            logging.basicConfig(level=logging.INFO, format=fmt)
            mne.set_log_level("WARNING")
        score = 0
        for i in range(1, 110):
            pipe = Pipeline(i)
            score += pipe.cross_validation("LEFT_RIGHT_OPENED", n=4, epochs=10)
        print("TEST COMPLETE WITH MEAN SCORE", score / 109)
        return 0
    except Exception as err:
        debug = "av" in locals() and hasattr(av, "debug") and av.debug
        logging.critical("Fatal error: %s", err, exc_info=debug)
        return 1


if __name__ == "__main__":
    sys.exit(main())
