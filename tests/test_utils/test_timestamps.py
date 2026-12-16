"""Tests for ``dynamic_foraging_processing.utils.timestamps``."""

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from dynamic_foraging_processing.utils.timestamps import (
    find_closest_timestamps,
    get_timestamps_reference_time,
)


def test_find_closest_timestamps_returns_nearest_position():
    """Each query maps to the nearest reference position."""
    query = np.array([0.42, 0.05, 1.55, 0.95, 0.85])
    reference = np.array([0.9, 0.1, 2.0, 0.4])

    positions = find_closest_timestamps(query, reference)

    np.testing.assert_array_equal(positions, np.array([3, 1, 2, 0, 0]))
    np.testing.assert_array_equal(reference[positions], np.array([0.4, 0.1, 2.0, 0.9, 0.9]))


def test_find_closest_timestamps_ties_resolve_to_earlier_reference():
    """When a query is equidistant between two references, the earlier one wins."""
    query = np.array([0.5])
    reference = np.array([0.0, 1.0])

    positions = find_closest_timestamps(query, reference)

    np.testing.assert_array_equal(positions, np.array([0]))


def test_find_closest_timestamps_accepts_lists():
    """Inputs are coerced via ``np.asarray``."""
    positions = find_closest_timestamps([0.1, 0.9], [0.0, 1.0])

    np.testing.assert_array_equal(positions, np.array([0, 1]))


def test_find_closest_timestamps_empty_reference_raises():
    """An empty reference array raises ``ValueError``."""
    with pytest.raises(ValueError, match="reference_timestamps must not be empty"):
        find_closest_timestamps(np.array([0.0]), np.array([]))


def test_get_timestamps_reference_time_maps_first_clock_tick_to_start():
    """The reference is the start time minus the earliest clock timestamp, so
    ``reference + first tick`` lands back on the start time (values from a real
    December 2026 session)."""
    start = datetime.fromisoformat("2026-12-10T13:29:49.597508-08:00")
    clock = np.array([572490.649728 + 0.002, 572490.649728, 575859.677728])

    reference = get_timestamps_reference_time(start, clock)

    assert reference == start - timedelta(seconds=572490.649728)
    assert reference + timedelta(seconds=572490.649728) == start
    # Clock reset ~6.6 days before the session (Thu Dec 3, 2026, ~10:28 PM PST).
    assert reference.astimezone(timezone.utc).date() == datetime(2026, 12, 4).date()


@pytest.mark.parametrize(
    ("start", "clock", "match"),
    [
        (datetime(2026, 12, 10, 13, 29, 49), np.array([1.0]), "must be timezone-aware"),
        (datetime(2026, 12, 10, tzinfo=timezone.utc), np.array([]), "must not be empty"),
    ],
)
def test_get_timestamps_reference_time_rejects_bad_inputs(start, clock, match):
    """A naive start time or an empty clock stream raises ``ValueError``."""
    with pytest.raises(ValueError, match=match):
        get_timestamps_reference_time(start, clock)
