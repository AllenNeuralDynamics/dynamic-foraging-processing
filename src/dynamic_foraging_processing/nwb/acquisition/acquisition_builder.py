"""Acquisition builder for NWB acquisition module."""

import typing as t

import numpy as np
import pandas as pd
from contraqctor.contract import AbsentStreamError, DataStream
from contraqctor.contract.camera import CameraData

from dynamic_foraging_processing.nwb.acquisition.models import (
    AcquisitionSeries,
    AcquisitionTable,
)
from dynamic_foraging_processing.nwb.utils import clean_for_nwb
from dynamic_foraging_processing.raw_data_loader import RawDataLoader, demuxed
from dynamic_foraging_processing.utils.rewards import ManualWaterTimes, get_reward_deliveries

if t.TYPE_CHECKING:
    from aind_behavior_dynamic_foraging.data_contract import DynamicForagingDataset
    from contraqctor.contract.harp import HarpRegister


class LickSource(t.NamedTuple):
    """Location of one lick port's signal in the raw dataset.

    Attributes
    ----------
    register : callable
        Picks the Harp digital-input register from the dataset, e.g.
        ``lambda dataset: dataset.behavior.harp_behavior.digital_input_state``
        for the standard behavior board, or
        ``lambda dataset: dataset.behavior.harp_lickometer_left.lick_state``
        for the lickometer board.
    port : str
        The bit-mask flag column (``"DI_PORT0"`` / ``"DI_PORT1"`` for the
        behavior board, ``"CHANNEL0"`` for the lickometer board).
    """

    register: t.Callable[["DynamicForagingDataset"], "HarpRegister"]
    port: str


#: Left licks on the standard behavior board: ``DigitalInputState`` ``DI_PORT0``.
DEFAULT_LEFT_LICK = LickSource(
    lambda dataset: dataset.behavior.harp_behavior.digital_input_state, "DI_PORT0"
)
#: Right licks on the standard behavior board: ``DigitalInputState`` ``DI_PORT1``.
DEFAULT_RIGHT_LICK = LickSource(
    lambda dataset: dataset.behavior.harp_behavior.digital_input_state, "DI_PORT1"
)


class AcquisitionBuilder:
    """Builds the NWB acquisition module from raw dynamic foraging data."""

    def __init__(self, loader: RawDataLoader):
        """Initialize the acquisition builder.

        Parameters
        ----------
        loader : RawDataLoader
            Loader providing access to the dynamic foraging dataset.
        """
        self.loader = loader

    def get_valve_writes(self) -> pd.DataFrame:
        """Get the raw valve command stream.

        Returns
        -------
        pandas.DataFrame
            ``Write`` messages from the ``OutputSet`` register under
            ``Behavior/HarpBehavior``, with one boolean column per output flag
            (``SUPPLY_PORT0``, ``SUPPLY_PORT1``, ...).
        """
        with demuxed(self.loader.dataset.behavior.harp_behavior.output_set) as output_set:
            data = output_set.data
        return data[data["message_type"] == "Write"]

    def get_trial_outcomes(self) -> pd.DataFrame:
        """Get the ``TrialOutcome`` software-event stream.

        Returns
        -------
        pandas.DataFrame
            The ``TrialOutcome`` stream under ``Behavior/SoftwareEvents``,
            indexed by trial timestamp with a ``data`` payload column.
        """
        return self.loader.dataset.behavior.software_events.trial_outcome.data

    @staticmethod
    def _optional_event_times(stream: DataStream) -> np.ndarray:
        """Get an optional ``Behavior/SoftwareEvents`` stream's event timestamps.

        Parameters
        ----------
        stream : contraqctor.contract.DataStream
            The optional software-event stream to read (e.g. ``LeftManualWater``).

        Returns
        -------
        numpy.ndarray
            The stream's event timestamps, or an empty array when the session
            does not have the stream. Only the timestamps are used; these events
            carry no payload this pipeline reads. Any other load error is raised.
        """
        try:
            data = stream.data
        except AbsentStreamError:
            return np.array([])
        return data.index.to_numpy()

    def get_go_cue_times(self) -> np.ndarray:
        """Get the hardware go-cue times.

        Returns
        -------
        numpy.ndarray
            Sorted timestamps of the ``Write`` messages in the sound card's
            ``PlaySoundOrFrequency`` register under ``Behavior/HarpSoundCard``.
        """
        data = self.loader.dataset.behavior.harp_sound_card.play_sound_or_frequency.data
        return np.sort(data[data["message_type"] == "Write"].index.to_numpy(dtype=float))

    def get_manual_water_times(self, *, is_right: bool) -> ManualWaterTimes:
        """Get one lick port's experimenter-triggered water times.

        The acquisition software emits four side-specific streams:
        ``{Left,Right}ManualWater`` for water given at an arbitrary moment and
        ``{Left,Right}ManualAutoReward`` for water triggered to land on the go
        cue. The side comes from the stream name, so no payload inspection is
        needed. Each stream is optional -- a session where the experimenter gave
        no water of that kind has no file -- and reads as an empty array.

        Parameters
        ----------
        is_right : bool
            ``True`` for the right lick port, ``False`` for the left.

        Returns
        -------
        ManualWaterTimes
            This port's ``unaligned`` and ``go_cue_aligned`` event timestamps.
        """
        events = self.loader.dataset.behavior.software_events
        if is_right:
            unaligned, go_cue_aligned = events.right_manual_water, events.right_manual_auto_reward
        else:
            unaligned, go_cue_aligned = events.left_manual_water, events.left_manual_auto_reward
        return ManualWaterTimes(
            unaligned=self._optional_event_times(unaligned),
            go_cue_aligned=self._optional_event_times(go_cue_aligned),
        )

    def get_lick_times(self, source: LickSource) -> np.ndarray:
        """Get the lick times for one lick port from a Harp digital-input stream.

        On the standard behavior board licks are read from
        ``HarpBehavior``/``DigitalInputState``, with left licks on ``DI_PORT0``
        and right licks on ``DI_PORT1``. The lickometer board exposes each side
        as its own device (``HarpLickometerLeft`` / ``HarpLickometerRight``)
        with a ``LickState`` stream and a ``CHANNEL0`` column.

        Parameters
        ----------
        source : LickSource
            The register and flag column of this lick port (e.g.
            :data:`DEFAULT_LEFT_LICK`).

        Returns
        -------
        numpy.ndarray
            Lick timestamps for the requested port. A lick device that is
            missing from the session raises rather than reading as no licks.
        """
        register = source.register(self.loader.dataset)
        with demuxed(register):
            data = register.data
        data = data[data["message_type"] == "Event"]
        licks = data[data[source.port].fillna(False).astype(bool)]
        return licks.index.to_numpy()

    def _lick_time_series(
        self, *, source: LickSource, name: str, side_label: str
    ) -> AcquisitionSeries:
        """Build one lick port's lick-time series from a Harp digital-input stream.

        Parameters
        ----------
        source : LickSource
            The register and flag column of this lick port's signal (e.g.
            :data:`DEFAULT_LEFT_LICK` for the standard behavior board's left
            port).
        name : str
            Acquisition series name.
        side_label : str
            Human-readable side label used in the description.

        Returns
        -------
        AcquisitionSeries
            The lick-time series for this lick port. The ``data`` array marks
            each timestamp as a detected lick (``True``).
        """
        lick_times = self.get_lick_times(source)
        device = source.register(self.loader.dataset).parent.name
        return AcquisitionSeries(
            name=name,
            data=np.ones(lick_times.shape[0], dtype=bool),
            timestamps=lick_times,
            unit="second",
            description=(
                f"The lick times of the {side_label} lick port ({source.port} on {device})."
            ),
        )

    def _reward_delivery_series(
        self,
        writes: pd.DataFrame,
        trial_outcomes: pd.DataFrame,
        go_cue_times: np.ndarray,
        manual_go_cue_aligned_times: np.ndarray,
        *,
        port_column: str,
        is_right: bool,
        name: str,
        side_label: str,
    ) -> AcquisitionSeries:
        """Build one lick port's reward-delivery series with reward annotations.

        Only valve-open events (``port_column`` is truthy) are reward
        deliveries; the ``data`` field annotates each as earned, auto, manual, or
        manual-go-cue-aligned via :func:`get_reward_deliveries`. Every valve
        opening is reported, so the series is a complete record of the water
        delivered at this port.

        Parameters
        ----------
        writes : pandas.DataFrame
            ``OutputSet`` ``Write`` messages indexed by timestamp.
        trial_outcomes : pandas.DataFrame
            The ``TrialOutcome`` stream, indexed by trial timestamp.
        go_cue_times : numpy.ndarray
            Hardware go-cue timestamps (see :meth:`get_go_cue_times`).
        manual_go_cue_aligned_times : numpy.ndarray
            This port's ``ManualAutoReward`` event timestamps.
        port_column : str
            Supply-port flag column for this side (``"SUPPLY_PORT0"`` left,
            ``"SUPPLY_PORT1"`` right).
        is_right : bool
            ``True`` for the right lick port, ``False`` for the left.
        name : str
            Acquisition series name.
        side_label : str
            Human-readable side label used in the description.

        Returns
        -------
        AcquisitionSeries
            The reward-delivery series for this lick port.
        """
        open_writes = writes[writes[port_column].fillna(False).astype(bool)]
        delivery_times = open_writes.index.to_numpy()
        annotations = get_reward_deliveries(
            delivery_times,
            trial_outcomes,
            go_cue_times,
            manual_go_cue_aligned_times,
            is_right=is_right,
        )
        return AcquisitionSeries(
            name=name,
            data=annotations,
            timestamps=delivery_times,
            unit="second",
            description=(
                f"The reward delivery time of the {side_label} lick port. The data field "
                "annotates whether the reward was earned, auto (task-triggered free water "
                "at the go cue), manual_go_cue_aligned (manual water requested for the go "
                "cue), or manual (any other water the task did not deliver)"
            ),
        )

    def build_acquisition(
        self,
        left_lick: LickSource = DEFAULT_LEFT_LICK,
        right_lick: LickSource = DEFAULT_RIGHT_LICK,
    ) -> t.List[t.Union[AcquisitionSeries, AcquisitionTable]]:
        """Build the NWB acquisition entries.

        Parameters
        ----------
        left_lick, right_lick : LickSource, optional
            Where to read each side's lick times. Defaults to the standard
            behavior board (``HarpBehavior``/``DigitalInputState`` on
            ``DI_PORT0``/``DI_PORT1``). For the lickometer board pass, e.g.,
            ``LickSource(lambda dataset: dataset.behavior.harp_lickometer_left.lick_state,
            "CHANNEL0")`` and the ``harp_lickometer_right`` equivalent.

        Returns
        -------
        list of AcquisitionSeries or AcquisitionTable
            Acquisition entries to write to the NWB acquisition module.
        """
        rewards = self.get_valve_writes()
        trial_outcomes = self.get_trial_outcomes()
        go_cue_times = self.get_go_cue_times()
        left_manual_water = self.get_manual_water_times(is_right=False)
        right_manual_water = self.get_manual_water_times(is_right=True)

        acquisition_streams = self.loader.get_all_raw_data()
        acqusition_streams_descriptions = self.loader.raw_data_stream_descriptions

        acquisiton_entries: t.List[t.Union[AcquisitionSeries, AcquisitionTable]] = []

        for stream_name, stream_data in acquisition_streams.items():
            # The NWB packages behavior data only; videos are out of scope.
            if isinstance(stream_data, CameraData):
                continue
            description = acqusition_streams_descriptions.get(stream_name)
            if description is None:
                description = ""
            acquisiton_entries.append(
                AcquisitionTable(
                    name=stream_name,
                    data=clean_for_nwb(stream_data),
                    description=description,
                )
            )

        acquisiton_entries.append(
            self._reward_delivery_series(
                rewards,
                trial_outcomes,
                go_cue_times,
                left_manual_water.go_cue_aligned,
                port_column="SUPPLY_PORT0",
                is_right=False,
                name="left_reward_delivery_time",
                side_label="left",
            )
        )
        acquisiton_entries.append(
            self._reward_delivery_series(
                rewards,
                trial_outcomes,
                go_cue_times,
                right_manual_water.go_cue_aligned,
                port_column="SUPPLY_PORT1",
                is_right=True,
                name="right_reward_delivery_time",
                side_label="right",
            )
        )
        acquisiton_entries.append(
            self._lick_time_series(
                source=left_lick,
                name="left_lick_time",
                side_label="left",
            )
        )
        acquisiton_entries.append(
            self._lick_time_series(
                source=right_lick,
                name="right_lick_time",
                side_label="right",
            )
        )

        return acquisiton_entries
