"""Tests for ``dynamic_foraging_processing.raw_data_loader.loader``."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from dynamic_foraging_processing.raw_data_loader import RawDataLoader, demuxed


def _make_stream(
    name,
    parent_name="Parent",
    is_collection=False,
    is_absent=False,
    has_error=False,
    errors=None,
    data="data",
    description="desc",
):
    """Build a mock stream with the attributes accessed by ``RawDataLoader``."""
    stream = MagicMock()
    stream.name = name
    stream.parent.name = parent_name
    stream.is_collection = is_collection
    stream.is_absent = is_absent
    stream.has_error = has_error
    stream.collect_errors.return_value = errors
    stream.data = data
    stream.description = description
    return stream


def _make_dataset(streams_for_load_all=None, streams_for_walk=None):
    """Build a mock dataset whose ``load_all().walk()`` and ``walk()`` yield the given streams."""
    dataset = MagicMock()
    loaded = MagicMock()
    loaded.walk.return_value = list(streams_for_load_all or [])
    dataset.load_all.return_value = loaded
    dataset.walk.return_value = list(streams_for_walk or [])
    return dataset


# ---------------------------------------------------------------------------
# __init__
# ---------------------------------------------------------------------------


def test_init_with_dataset():
    """Provided dataset is stored and ``_build_dataset`` is not called."""
    ds = _make_dataset()
    loader = RawDataLoader(path="some/path", dataset=ds)
    assert loader.dataset is ds
    assert loader.path == "some/path"
    assert loader.raise_on_error is False


def test_init_without_dataset_builds():
    """When dataset is ``None`` the temp builder is invoked."""
    built = _make_dataset()
    with patch(
        "dynamic_foraging_processing.raw_data_loader.loader._build_dataset",
        return_value=built,
    ) as build_mock:
        loader = RawDataLoader(path="root")
    build_mock.assert_called_once_with("root")
    assert loader.dataset is built
    assert loader.raise_on_error is False


def test_init_raise_on_error_true():
    """``raise_on_error`` flag is stored on the instance."""
    loader = RawDataLoader(path="p", dataset=_make_dataset(), raise_on_error=True)
    assert loader.raise_on_error is True


# ---------------------------------------------------------------------------
# get_all_raw_data
# ---------------------------------------------------------------------------


def test_get_all_raw_data_collection_without_errors_is_skipped():
    """Collection streams without errors are skipped; leaves are collected."""
    collection = _make_stream("Col", is_collection=True, errors=None)
    leaf = _make_stream("Leaf", parent_name="Col", data="payload")
    ds = _make_dataset(streams_for_load_all=[collection, leaf])
    loader = RawDataLoader(path="p", dataset=ds)
    assert loader.get_all_raw_data() == {"Col.Leaf": "payload"}


def test_get_all_raw_data_collection_with_errors_no_raise():
    """Collection errors are logged and skipped when ``raise_on_error`` is False."""
    collection = _make_stream("Col", is_collection=True, errors=["boom"])
    ds = _make_dataset(streams_for_load_all=[collection])
    loader = RawDataLoader(path="p", dataset=ds, raise_on_error=False)
    assert loader.get_all_raw_data() == {}


def test_get_all_raw_data_collection_with_errors_raise():
    """Collection errors raise when ``raise_on_error`` is True."""
    collection = _make_stream("Col", is_collection=True, errors=["boom"])
    ds = _make_dataset(streams_for_load_all=[collection])
    loader = RawDataLoader(path="p", dataset=ds, raise_on_error=True)
    with pytest.raises(ValueError):
        loader.get_all_raw_data()


def test_get_all_raw_data_skips_absent_optional_streams():
    """Absent optional streams are left out without warning or raising."""
    absent = _make_stream("LeftManualWater", parent_name="SoftwareEvents", is_absent=True)
    leaf = _make_stream("Leaf", parent_name="Col", data="payload")
    ds = _make_dataset(streams_for_load_all=[absent, leaf])
    loader = RawDataLoader(path="p", dataset=ds, raise_on_error=True)
    assert loader.get_all_raw_data() == {"Col.Leaf": "payload"}


def test_get_all_raw_data_leaf_has_error_no_raise():
    """Leaf errors are skipped when ``raise_on_error`` is False."""
    leaf = _make_stream(
        "Leaf",
        parent_name="Col",
        has_error=True,
        errors=["bad"],
        data="payload",
    )
    ds = _make_dataset(streams_for_load_all=[leaf])
    loader = RawDataLoader(path="p", dataset=ds, raise_on_error=False)
    assert "Col.Leaf" not in loader.get_all_raw_data()


def test_get_all_raw_data_leaf_has_error_raise():
    """Leaf errors raise when ``raise_on_error`` is True."""
    leaf = _make_stream("Leaf", parent_name="Col", has_error=True, errors=["bad"])
    ds = _make_dataset(streams_for_load_all=[leaf])
    loader = RawDataLoader(path="p", dataset=ds, raise_on_error=True)
    with pytest.raises(ValueError):
        loader.get_all_raw_data()


# ---------------------------------------------------------------------------
# raw_data_stream_descriptions
# ---------------------------------------------------------------------------


def test_raw_data_stream_descriptions():
    """Maps ``parent.name`` to each stream description."""
    s1 = _make_stream("A", parent_name="P", description="d1")
    s2 = _make_stream("B", parent_name="P", description="d2")
    ds = _make_dataset(streams_for_walk=[s1, s2])
    loader = RawDataLoader(path="p", dataset=ds)
    assert loader.raw_data_stream_descriptions == {"P.A": "d1", "P.B": "d2"}


# ---------------------------------------------------------------------------
# demuxed
# ---------------------------------------------------------------------------


def test_demuxed_switches_bit_masks_on_only_inside_the_block():
    """The flag is on while reading and restored afterwards, even on error."""
    register = SimpleNamespace(demux_bit_masks=False)
    with demuxed(register) as inside:
        assert inside is register
        assert register.demux_bit_masks is True
    assert register.demux_bit_masks is False

    with pytest.raises(RuntimeError):
        with demuxed(register):
            raise RuntimeError("read failed")
    assert register.demux_bit_masks is False


def test_demuxed_leaves_an_already_demuxed_register_alone():
    """A register already demuxed stays demuxed (its cache is not dropped)."""
    register = SimpleNamespace(demux_bit_masks=True)
    with demuxed(register):
        assert register.demux_bit_masks is True
    assert register.demux_bit_masks is True
