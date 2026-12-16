"""Timestamp matching and Harp-to-wall-clock utilities."""

from datetime import datetime, timedelta

import numpy as np


def get_timestamps_reference_time(
    acquisition_start_time: datetime,
    clock_timestamps: np.ndarray,
) -> datetime:
    """Return the wall-clock time at which the session's Harp clock read 0.

    The Harp clock generator counts seconds from its last reset, not from a
    fixed epoch, so the mapping to wall-clock time is fixed per session by
    pairing the acquisition start time with the clock generator's first
    timestamp. Any Harp timestamp ``ts`` from the session then maps to wall-clock
    time as ``reference + timedelta(seconds=ts)``.

    Parameters
    ----------
    acquisition_start_time : datetime.datetime
        The session's wall-clock start time. Must be timezone-aware.
    clock_timestamps : numpy.ndarray
        Harp timestamps (s) of the clock generator's ``Counter`` register; the
        earliest is taken as the Harp time at session start.

    Returns
    -------
    datetime.datetime
        The timezone-aware wall-clock time corresponding to Harp time 0, i.e.
        the NWB file's ``timestamps_reference_time``.

    Raises
    ------
    ValueError
        If ``acquisition_start_time`` is naive or ``clock_timestamps`` is empty.

    Examples
    --------
    >>> from datetime import datetime, timezone
    >>> import numpy as np
    >>> start = datetime(2026, 12, 10, 21, 29, 49, tzinfo=timezone.utc)
    >>> get_timestamps_reference_time(start, np.array([86400.0, 86401.0]))
    datetime.datetime(2026, 12, 9, 21, 29, 49, tzinfo=datetime.timezone.utc)
    """
    if acquisition_start_time.tzinfo is None:
        raise ValueError(
            f"acquisition_start_time {acquisition_start_time.isoformat()} must be timezone-aware"
        )
    clock_timestamps = np.asarray(clock_timestamps, dtype=float)
    if clock_timestamps.size == 0:
        raise ValueError("clock_timestamps must not be empty")
    return acquisition_start_time - timedelta(seconds=float(clock_timestamps.min()))


def find_closest_timestamps(
    timestamps: np.ndarray,
    reference_timestamps: np.ndarray,
) -> np.ndarray:
    """Find the closest ``reference_timestamps`` for each entry in ``timestamps``.

    Parameters
    ----------
    timestamps : numpy.ndarray
        Query timestamps to match against ``reference_timestamps``.
    reference_timestamps : numpy.ndarray
        Candidate timestamps to search within.

    Returns
    -------
    numpy.ndarray
        Integer positions into ``reference_timestamps`` giving, for each query
        timestamp, the index of the nearest candidate timestamp.

    Examples
    --------
    Match query timestamps to the nearest reference timestamp. Note that
    references are not required to be sorted, multiple queries can map to the
    same reference, and ties resolve to the earlier reference:

    >>> import numpy as np
    >>> from dynamic_foraging_processing.utils import find_closest_timestamps
    >>> query_times = np.array([0.42, 0.05, 1.55, 0.95, 0.85])
    >>> reference_times = np.array([0.9, 0.1, 2.0, 0.4])
    >>> positions = find_closest_timestamps(query_times, reference_times)
    >>> positions
    array([3, 1, 2, 0, 0])
    >>> reference_times[positions]
    array([0.4, 0.1, 2. , 0.9, 0.9])

    Use the returned positions to align rows of a reference-indexed DataFrame:

    >>> import pandas as pd
    >>> trial_outcome_df = pd.DataFrame(
    ...     {"outcome": ["earned", "manual", "automatic", "earned"]},
    ...     index=reference_times,
    ... )
    >>> trial_outcome_df.iloc[positions]["outcome"].tolist()
    ['earned', 'manual', 'automatic', 'earned', 'earned']
    """
    timestamps = np.asarray(timestamps)
    reference_timestamps = np.asarray(reference_timestamps)

    if reference_timestamps.size == 0:
        raise ValueError("reference_timestamps must not be empty")

    sort_order = np.argsort(reference_timestamps)
    sorted_refs = reference_timestamps[sort_order]

    right_idx = np.searchsorted(sorted_refs, timestamps)
    right_idx = np.clip(right_idx, 1, len(sorted_refs) - 1)
    left_idx = right_idx - 1

    pick_left = (timestamps - sorted_refs[left_idx]) <= (sorted_refs[right_idx] - timestamps)
    closest_sorted = np.where(pick_left, left_idx, right_idx)
    return sort_order[closest_sorted]
