import numpy as np
from pathlib import Path


def split_in_bins(arr: np.ndarray, bins: int):
    """Return an array of bin indices for each arr element."""
    return np.digitize(arr, bins)


def bin_indices(bins: np.ndarray, values: np.ndarray):
    """Calculate the bin indices each value would fit in.

    Match `np.histogram`: internal edges belong to the bin on their
    right, while the final edge belongs to the last bin.
    """
    n_bins = len(bins) - 1
    return np.clip(
        np.searchsorted(bins, values, side="right") - 1,
        0,
        n_bins - 1,
    )



def emb_id(emb: Path | str) -> int:
    """Retun the number that identifies a given embryos.

    Assumes that embryos are always named as emb + id, e.g: `emb21`."""
    if isinstance(emb, Path):
        emb = emb.stem
    return int(emb[3:])
