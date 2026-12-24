"""Raw data loader for dynamic foraging datasets."""

import contextlib
import logging
import os
import typing as t

import pandas as pd
from aind_behavior_dynamic_foraging.data_contract import dataset as _build_dataset

if t.TYPE_CHECKING:
    from aind_behavior_dynamic_foraging.data_contract import DynamicForagingDataset
    from contraqctor.contract.harp import HarpRegister

logger = logging.getLogger(__name__)


@contextlib.contextmanager
def demuxed(register: "HarpRegister") -> t.Iterator["HarpRegister"]:
    """Read a Harp bit-mask register with one boolean column per flag.

    ``contraqctor`` reads a bit-mask register (e.g. ``OutputSet``,
    ``DigitalInputState``) as a single integer ``value`` column by default;
    with ``demux_bit_masks`` each flag becomes its own column (``SUPPLY_PORT0``,
    ``DI_PORT0``, ...). The flag is switched on only for the duration of the
    block and then back off, so the shared dataset stays at the contract
    default: the contract QC suites read some bit masks (e.g. the clock
    generator's ``ClockConfiguration``) as integers, and the NWB raw tables do
    not depend on which reader touched a register first. Changing the flag drops
    the register's cache, so data read inside the block is re-read afterwards.

    Parameters
    ----------
    register : contraqctor.contract.harp.HarpRegister
        The bit-mask register to read.

    Yields
    ------
    contraqctor.contract.harp.HarpRegister
        ``register``, with ``demux_bit_masks`` on.
    """
    if register.demux_bit_masks:
        yield register
        return
    register.demux_bit_masks = True
    try:
        yield register
    finally:
        register.demux_bit_masks = False


class RawDataLoader:
    """Loads raw dynamic foraging data using the aind-behavior-dynamic-foraging data contract."""

    def __init__(
        self,
        path: t.Union[str, os.PathLike],
        dataset: t.Optional["DynamicForagingDataset"] = None,
        raise_on_error: bool = False,
    ):
        """Initialize the raw data loader.

        Parameters
        ----------
        path : os.PathLike
            Path to the dataset root directory.
        dataset : DynamicForagingDataset, optional
            Pre-built dataset. If ``None``, the dataset is opened with the
            contract for the session's version (read from its task logic).
        raise_on_error : bool, optional
            If ``True``, raise on errors encountered while loading data.
            Defaults to ``False``.
        """
        if dataset is None:
            dataset = _build_dataset(path)
        self.path = path
        self.dataset = dataset
        self.raise_on_error = raise_on_error

    def get_all_raw_data(self) -> t.Dict[str, t.Union[pd.DataFrame, t.Dict]]:
        """Raw data loaded from ``self.dataset``.

        Optional streams absent from the session (e.g. no manual water given)
        are left out; they are not errors.

        Returns
        -------
        dict of str to pandas.DataFrame or dict
            Mapping of stream name to the stream's loaded data.
        """
        streams = self.dataset.load_all()
        raw_data_dict: t.Dict[str, t.Union[pd.DataFrame, t.Dict]] = {}
        for stream in streams.walk():
            if stream.is_collection:  # only process leaf nodes for data
                err = stream.collect_errors()
                if err:
                    logger.warning(f"Collection stream {stream.name} has errors: {err}")
                    if self.raise_on_error:
                        raise ValueError(f"Collection stream {stream.name} has errors: {err}")
                continue

            if stream.is_absent:
                continue

            if stream.has_error:
                logger.warning(
                    f"Stream {stream.name} has error: {stream.collect_errors()}. Skipping"
                )
                if self.raise_on_error:
                    raise ValueError(f"Stream {stream.name} has error: {stream.collect_errors()}")
                continue

            raw_data_dict[f"{stream.parent.name}.{stream.name}"] = stream.data
            logger.debug(f"Stream {stream.name} loaded successfully.")

        return raw_data_dict

    @property
    def raw_data_stream_descriptions(self) -> t.Dict[str, str]:
        """Descriptions for each stream in ``self.dataset``
        Will mainly be used for NWB.

        Returns
        -------
        dict of str to str
            Mapping of stream name to the stream's description.
        """
        return {
            f"{stream.parent.name}.{stream.name}": stream.description
            for stream in self.dataset.walk()
        }
