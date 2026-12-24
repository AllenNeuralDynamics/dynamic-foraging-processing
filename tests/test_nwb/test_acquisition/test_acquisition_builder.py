"""Tests for ``dynamic_foraging_processing.nwb.acquisition.acquisition_builder``."""

from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from contraqctor.contract import AbsentStreamError
from contraqctor.contract.camera import CameraData

from dynamic_foraging_processing.nwb.acquisition import (
    DEFAULT_LEFT_LICK,
    DEFAULT_RIGHT_LICK,
    AcquisitionBuilder,
    LickSource,
)
from dynamic_foraging_processing.nwb.acquisition.models import (
    AcquisitionSeries,
    AcquisitionTable,
)


class _FakeStream:
    """Leaf stream exposing ``data`` and ``demux_bit_masks`` like the contract.

    Records whether bit masks were demuxed when the data was read, so tests can
    check that bit-mask registers are read with one column per flag.
    """

    def __init__(self, data):
        """Store the stream's data."""
        self._data = data
        self.demux_bit_masks = False
        self.read_demuxed = None

    @property
    def data(self):
        """Return the stored data, noting the demux setting it was read with."""
        self.read_demuxed = self.demux_bit_masks
        return self._data


class _AbsentStream:
    """An optional stream the session does not have."""

    @property
    def data(self):
        """Raise like an absent optional contraqctor stream."""
        raise AbsentStreamError("absent")


def _camel(name):
    """Map a contract attribute name to its stream name (``harp_behavior`` -> ``HarpBehavior``)."""
    return "".join(part.capitalize() for part in name.split("_"))


class _FakeNode:
    """Dataset node navigated by attribute (typed contract) or by stream name.

    A missing attribute is an absent optional stream; a missing name raises
    ``KeyError``, as in the contract. Each child gets its stream ``name`` and
    ``parent``, as in the contract.
    """

    def __init__(self, children):
        """Store the child nodes by stream name and attach them to this node."""
        self._children = children
        for name, child in children.items():
            child.name = name
            child.parent = self

    def __getitem__(self, name):
        """Return the named child, raising ``KeyError`` if absent."""
        return self._children[name]

    def __getattr__(self, name):
        """Return the child for a contract attribute, or an absent stream."""
        return self._children.get(_camel(name), _AbsentStream())


def _make_output_set_frame() -> pd.DataFrame:
    """Build a demuxed OutputSet-like DataFrame with Write and non-Write rows.

    Left valve opens once (SUPPLY_PORT0 high at 0.1); the right valve opens twice
    (SUPPLY_PORT1 high at 0.3 and 0.5).
    """
    return pd.DataFrame(
        {
            "message_type": ["Write", "Read", "Write", "Write"],
            "SUPPLY_PORT0": [True, False, False, False],
            "SUPPLY_PORT1": [False, False, True, True],
        },
        index=pd.Index([0.1, 0.2, 0.3, 0.5], name="time"),
    )


def _outcome_payload(auto, *, choice=True) -> dict:
    """Return a serialized ``TrialOutcome`` payload with the given auto-response.

    Free water is flagged as scheduled autowater in ``metadata.extra`` so the
    annotation can attribute it; the channel alone does not name the mechanism.
    """
    return {
        "trial": {
            "p_reward_left": 1.0,
            "p_reward_right": 1.0,
            "response_deadline_duration": 3.0,
            "reward_consumption_duration": 1.0,
            "quiescence_period_duration": 0.5,
            "inter_trial_interval_duration": 4.0,
            "is_auto_reward_right": auto,
            "metadata": {"extra": {"is_autowater": auto is not None}},
        },
        "is_right_choice": choice,
        "is_rewarded": True,
    }


def _make_trial_outcome_frame() -> pd.DataFrame:
    """Two trials: a rewarded left choice ending at 0.1, right autowater ending at 0.4."""
    return pd.DataFrame(
        {"data": [_outcome_payload(None, choice=False), _outcome_payload(True)]},
        index=pd.Index([0.1, 0.4], name="time"),
    )


def _make_go_cue_frame() -> pd.DataFrame:
    """Sound-card go cues at 0.05 and 0.3, plus a ``Read`` row that is not a go cue."""
    return pd.DataFrame(
        {"message_type": ["Write", "Read", "Write"]},
        index=pd.Index([0.05, 0.2, 0.3], name="time"),
    )


def _make_response_frame() -> pd.DataFrame:
    """One ``Response`` event per trial, just before each trial's outcome."""
    return pd.DataFrame(
        {"data": [{"Item1": 0.05, "Item2": False}, {"Item1": 0.35, "Item2": True}]},
        index=pd.Index([0.05, 0.35], name="time"),
    )


def _manual_water_frame(*times: float) -> pd.DataFrame:
    """Build a manual-water software-event stream firing at ``times``.

    Only the index is read, so the payload is a placeholder.
    """
    return pd.DataFrame({"data": [True] * len(times)}, index=pd.Index(list(times), name="time"))


def _make_digital_input_frame() -> pd.DataFrame:
    """Build a demuxed DigitalInputState frame: left licks at 1.0, right at 2.0/2.5.

    Includes a non-Event ``Read`` row at 0.5 with ``DI_PORT0`` latched high; it
    reports register state rather than a lick and must be filtered out.
    """
    return pd.DataFrame(
        {
            "message_type": ["Read", "Event", "Event", "Event"],
            "DI_PORT0": [True, True, False, False],
            "DI_PORT1": [False, False, True, True],
        },
        index=pd.Index([0.5, 1.0, 2.0, 2.5], name="time"),
    )


def _make_dataset(**manual_water_streams):
    """Build a path-aware fake dataset rooted at ``Behavior``.

    Manual-water streams are optional per session, so only the ones named in
    ``manual_water_streams`` (e.g. ``RightManualWater=_manual_water_frame(0.49)``)
    are present; the rest are absent, as they are for a session where the
    experimenter gave no water of that kind.
    """
    return _FakeNode(
        {
            "Behavior": _FakeNode(
                {
                    "HarpBehavior": _FakeNode(
                        {
                            "OutputSet": _FakeStream(_make_output_set_frame()),
                            "DigitalInputState": _FakeStream(_make_digital_input_frame()),
                        }
                    ),
                    "HarpSoundCard": _FakeNode(
                        {"PlaySoundOrFrequency": _FakeStream(_make_go_cue_frame())}
                    ),
                    "SoftwareEvents": _FakeNode(
                        {
                            "TrialOutcome": _FakeStream(_make_trial_outcome_frame()),
                            "Response": _FakeStream(_make_response_frame()),
                            **{
                                name: _FakeStream(frame)
                                for name, frame in manual_water_streams.items()
                            },
                        }
                    ),
                }
            )
        }
    )


def _make_loader(dataset=None) -> MagicMock:
    """Build a mock loader backed by a path-aware fake dataset."""
    loader = MagicMock()
    loader.dataset = dataset if dataset is not None else _make_dataset()
    loader.get_all_raw_data.return_value = {
        "Behavior.RawStream": pd.DataFrame({"x": [1, 2, 3]}),
    }
    loader.raw_data_stream_descriptions = {"Behavior.RawStream": "raw stream desc"}
    return loader


def test_init_stores_loader():
    """The provided loader is stored on the instance."""
    loader = _make_loader()
    builder = AcquisitionBuilder(loader=loader)
    assert builder.loader is loader


def test_get_valve_writes_filters_to_write_messages():
    """Only ``Write`` rows are returned, read with demuxed bit masks and restored."""
    dataset = _make_dataset()
    builder = AcquisitionBuilder(loader=_make_loader(dataset))

    result = builder.get_valve_writes()

    assert list(result["message_type"]) == ["Write", "Write", "Write"]
    assert list(result.index) == [0.1, 0.3, 0.5]
    output_set = dataset["Behavior"]["HarpBehavior"]["OutputSet"]
    assert output_set.read_demuxed is True
    assert output_set.demux_bit_masks is False


def test_get_go_cue_times_returns_sorted_write_messages():
    """Only the sound card's ``WRITE`` messages are go cues."""
    builder = AcquisitionBuilder(loader=_make_loader())

    np.testing.assert_array_equal(builder.get_go_cue_times(), np.array([0.05, 0.3]))


def test_get_manual_water_times_selects_streams_by_side():
    """The side comes from the stream name, not from an event payload."""
    dataset = _make_dataset(
        LeftManualWater=_manual_water_frame(0.11),
        LeftManualAutoReward=_manual_water_frame(0.12),
        RightManualWater=_manual_water_frame(0.49),
        RightManualAutoReward=_manual_water_frame(0.31, 0.32),
    )
    builder = AcquisitionBuilder(loader=_make_loader(dataset))

    left = builder.get_manual_water_times(is_right=False)
    right = builder.get_manual_water_times(is_right=True)

    np.testing.assert_array_equal(left.unaligned, np.array([0.11]))
    np.testing.assert_array_equal(left.go_cue_aligned, np.array([0.12]))
    np.testing.assert_array_equal(right.unaligned, np.array([0.49]))
    np.testing.assert_array_equal(right.go_cue_aligned, np.array([0.31, 0.32]))


def test_get_manual_water_times_returns_empty_when_absent():
    """Missing manual-water streams yield empty arrays, not an error.

    Each stream only exists when the experimenter gave water of that kind, so a
    session with no manual water at all has none of the four files.
    """
    builder = AcquisitionBuilder(loader=_make_loader(_make_dataset()))

    for is_right in (False, True):
        times = builder.get_manual_water_times(is_right=is_right)
        assert times.unaligned.size == 0
        assert times.go_cue_aligned.size == 0


def test_get_lick_times_selects_di_port_by_side():
    """Left licks come from DI_PORT0 and right licks from DI_PORT1, read demuxed."""
    dataset = _make_dataset()
    builder = AcquisitionBuilder(loader=_make_loader(dataset))

    np.testing.assert_array_equal(builder.get_lick_times(DEFAULT_LEFT_LICK), np.array([1.0]))
    np.testing.assert_array_equal(builder.get_lick_times(DEFAULT_RIGHT_LICK), np.array([2.0, 2.5]))
    digital_input = dataset["Behavior"]["HarpBehavior"]["DigitalInputState"]
    assert digital_input.read_demuxed is True
    assert digital_input.demux_bit_masks is False


def test_get_lick_times_ignores_non_event_rows():
    """Only Event rows are licks; latched-high Read/Write rows are ignored."""
    builder = AcquisitionBuilder(loader=_make_loader())

    # DI_PORT0 is high in the Read row at 0.5 and the Event row at 1.0; only the
    # Event-row timestamp is returned.
    np.testing.assert_array_equal(builder.get_lick_times(DEFAULT_LEFT_LICK), np.array([1.0]))


def test_get_manual_water_times_raises_on_other_load_errors():
    """Only an absent stream reads as empty; a stream that fails to read raises."""

    class _BrokenStream:
        """A stream whose read fails."""

        @property
        def data(self):
            """Raise like a stream whose file could not be parsed."""
            raise ValueError("corrupt")

    dataset = _make_dataset()
    dataset["Behavior"]["SoftwareEvents"]._children["LeftManualWater"] = _BrokenStream()
    builder = AcquisitionBuilder(loader=_make_loader(dataset))

    with pytest.raises(ValueError, match="corrupt"):
        builder.get_manual_water_times(is_right=False)


def test_get_lick_times_reads_a_custom_source():
    """A ``LickSource`` can point at another register, e.g. a lickometer board."""
    lick_state = _FakeStream(
        pd.DataFrame(
            {"message_type": ["Event", "Event"], "CHANNEL0": [True, False]},
            index=pd.Index([4.0, 5.0], name="time"),
        )
    )
    dataset = _FakeNode(
        {"Behavior": _FakeNode({"HarpLickometerLeft": _FakeNode({"LickState": lick_state})})}
    )
    builder = AcquisitionBuilder(loader=_make_loader(dataset))
    source = LickSource(lambda ds: ds.behavior.harp_lickometer_left.lick_state, "CHANNEL0")

    np.testing.assert_array_equal(builder.get_lick_times(source), np.array([4.0]))


def test_get_lick_times_raises_when_the_lick_device_is_missing():
    """A lick device missing from the session fails loudly instead of reading as no licks."""
    builder = AcquisitionBuilder(loader=_make_loader(_FakeNode({"Behavior": _FakeNode({})})))
    source = LickSource(lambda ds: ds.behavior.harp_lickometer_left.lick_state, "CHANNEL0")

    with pytest.raises(AttributeError):
        builder.get_lick_times(source)


def test_build_acquisition_returns_populated_list():
    """``build_acquisition`` returns the table plus reward and lick port series."""
    builder = AcquisitionBuilder(loader=_make_loader())

    acquisition = builder.build_acquisition()

    assert isinstance(acquisition, list)
    assert len(acquisition) == 5

    table, left_reward, right_reward, left_lick, right_lick = acquisition
    assert isinstance(table, AcquisitionTable)
    assert table.name == "Behavior.RawStream"
    assert table.description == "raw stream desc"

    # Left reward: the rewarded left choice's delivery, after trial 0's go cue.
    assert isinstance(left_reward, AcquisitionSeries)
    np.testing.assert_array_equal(left_reward.timestamps, np.array([0.1]))
    np.testing.assert_array_equal(left_reward.data, np.array(["earned"]))
    assert left_reward.name == "left_reward_delivery_time"
    assert left_reward.unit == "second"
    assert "left lick port" in left_reward.description

    # Right reward: autowater at trial 1's go cue (0.3) is auto; the later opening
    # at 0.5 is not the task's delivery, so it is manual.
    assert isinstance(right_reward, AcquisitionSeries)
    np.testing.assert_array_equal(right_reward.timestamps, np.array([0.3, 0.5]))
    np.testing.assert_array_equal(right_reward.data, np.array(["auto", "manual"]))
    assert right_reward.name == "right_reward_delivery_time"
    assert "right lick port" in right_reward.description

    # Lick series: timestamps from the DI ports, data marks each as a lick.
    assert left_lick.name == "left_lick_time"
    np.testing.assert_array_equal(left_lick.timestamps, np.array([1.0]))
    np.testing.assert_array_equal(left_lick.data, np.array([True]))
    assert "DI_PORT0" in left_lick.description

    assert right_lick.name == "right_lick_time"
    np.testing.assert_array_equal(right_lick.timestamps, np.array([2.0, 2.5]))
    np.testing.assert_array_equal(right_lick.data, np.array([True, True]))
    assert "DI_PORT1" in right_lick.description


def test_build_acquisition_annotates_manual_auto_reward_separately():
    """A ``ManualAutoReward`` request claims the next free water on its own port.

    The right request claims trial 1's autowater. The left request finds no left
    free water after it, so the left earned delivery is untouched.
    """
    builder = AcquisitionBuilder(
        loader=_make_loader(
            _make_dataset(
                RightManualAutoReward=_manual_water_frame(0.2),
                LeftManualAutoReward=_manual_water_frame(0.2),
            )
        )
    )

    _, left_reward, right_reward, _, _ = builder.build_acquisition()

    np.testing.assert_array_equal(left_reward.data, np.array(["earned"]))
    np.testing.assert_array_equal(right_reward.data, np.array(["manual_go_cue_aligned", "manual"]))


def test_build_acquisition_defaults_none_description_to_empty_string():
    """A None stream description falls back to "" so the table validates."""
    loader = _make_loader()
    loader.raw_data_stream_descriptions = {"Behavior.RawStream": None}
    builder = AcquisitionBuilder(loader=loader)

    table = builder.build_acquisition()[0]

    assert table.description == ""


def test_build_acquisition_skips_camera_streams():
    """Camera streams are not packaged; only behavior tables reach acquisition."""
    loader = _make_loader()
    loader.get_all_raw_data.return_value["BehaviorVideos.FaceCamera"] = CameraData(
        metadata=pd.DataFrame({"ReferenceTime": [0.0]}), video_path="video.mp4"
    )
    builder = AcquisitionBuilder(loader=loader)

    names = [entry.name for entry in builder.build_acquisition()]

    assert "BehaviorVideos.FaceCamera" not in names
    assert "Behavior.RawStream" in names
