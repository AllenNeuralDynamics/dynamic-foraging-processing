"""Tests for ``dynamic_foraging_processing.pipeline._pipeline``."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from aind_data_schema.core.processing import Processing, ProcessName

from dynamic_foraging_processing.nwb.acquisition.acquisition_builder import LickSource
from dynamic_foraging_processing.nwb.acquisition.models import (
    AcquisitionSeries,
    AcquisitionTable,
)
from dynamic_foraging_processing.pipeline import _pipeline
from dynamic_foraging_processing.pipeline._pipeline import Pipeline
from dynamic_foraging_processing.processing.models import TrialConfig
from dynamic_foraging_processing.utils.rewards import ManualWaterTimes


def _make_loader() -> MagicMock:
    """Build a mock loader with a dataset and a metadata path."""
    loader = MagicMock()
    loader.dataset = object()
    loader.path = Path("dataset")
    return loader


def _make_pipeline() -> Pipeline:
    """Build a pipeline whose internal builders are replaced with mocks."""
    pipeline = Pipeline(_make_loader())
    pipeline._acquisition_builder = MagicMock()
    pipeline._trial_table_builder = MagicMock()
    return pipeline


def _trials_frame() -> pd.DataFrame:
    """Two-trial table with the period columns plus one modeled, one unmodeled column.

    The second trial's ``ITI_stop_time`` is ``NaN``, as it is on the last trial
    of a session whose ``EndSession`` stream was unavailable.
    """
    return pd.DataFrame(
        {
            "quiescent_start_time": [0.0, 1.0],
            "ITI_start_time": [0.4, 1.4],
            "ITI_stop_time": [1.0, np.nan],
            "animal_response": [0, 1],
            "not_in_model": [7, 8],
        }
    )


class _FakeSeries:
    """Stand-in for an NWB acquisition series exposing ``data``/``timestamps``."""

    def __init__(self, data, timestamps):
        """Store the series arrays."""
        self.data = data
        self.timestamps = timestamps


def test_init_stores_config_and_builds_helpers():
    """``__init__`` stores the loader/lick sources and constructs the builders."""
    loader = _make_loader()
    left = LickSource("HarpLickometerLeft", "LickState", "Channel0")

    pipeline = Pipeline(loader, left_lick=left, raise_on_error=True)

    assert pipeline.loader is loader
    assert pipeline.left_lick is left
    assert pipeline.right_lick == _pipeline._DEFAULT_RIGHT_LICK
    assert pipeline.raise_on_error is True
    assert pipeline._acquisition_builder.loader is loader
    assert pipeline._trial_table_builder.dataset is loader.dataset
    assert pipeline._trial_table_builder.raise_on_error is True


def test_build_acquisition_delegates_with_lick_sources():
    """``build_acquisition`` forwards the configured lick sources to the builder."""
    pipeline = _make_pipeline()
    pipeline._acquisition_builder.build_acquisition.return_value = ["entry"]

    result = pipeline.build_acquisition()

    assert result == ["entry"]
    pipeline._acquisition_builder.build_acquisition.assert_called_once_with(
        left_lick=pipeline.left_lick,
        right_lick=pipeline.right_lick,
    )


def test_build_trials_delegates_to_builder():
    """``build_trials`` returns the trials-table builder's frame."""
    pipeline = _make_pipeline()
    frame = _trials_frame()
    pipeline._trial_table_builder.build.return_value = frame

    assert pipeline.build_trials() is frame
    pipeline._trial_table_builder.build.assert_called_once_with()


def _reference_time_pipeline(tmp_path, counter_index) -> Pipeline:
    """Pipeline over a temp ``acquisition.json`` and a mocked ``Counter`` stream."""
    (tmp_path / "acquisition.json").write_text(
        '{"acquisition_start_time": "2026-12-10T13:29:49.597508-08:00"}'
    )
    pipeline = _make_pipeline()
    pipeline.loader.path = str(tmp_path)
    pipeline.loader.dataset = MagicMock()
    counter = pipeline.loader.dataset.at.return_value.at.return_value.at.return_value
    counter.load.return_value.data = pd.DataFrame(
        {"Counter": range(len(counter_index))}, index=pd.Index(counter_index, dtype=float)
    )
    return pipeline


def test_build_timestamps_reference_time_pairs_start_with_first_clock_tick(tmp_path):
    """The reference pairs ``acquisition_start_time`` with the earliest ``Counter`` tick."""
    pipeline = _reference_time_pipeline(tmp_path, [572490.651728, 572490.649728])

    reference = pipeline.build_timestamps_reference_time()

    pipeline.loader.dataset.at.assert_called_once_with("Behavior")
    pipeline.loader.dataset.at.return_value.at.assert_called_once_with("HarpClockGenerator")
    pipeline.loader.dataset.at.return_value.at.return_value.at.assert_called_once_with("Counter")
    start = datetime.fromisoformat("2026-12-10T13:29:49.597508-08:00")
    assert reference == start - timedelta(seconds=572490.649728)


def test_build_timestamps_reference_time_rejects_empty_counter(tmp_path):
    """An empty clock generator ``Counter`` stream raises ``ValueError``."""
    pipeline = _reference_time_pipeline(tmp_path, [])

    with pytest.raises(ValueError, match="Counter stream is empty"):
        pipeline.build_timestamps_reference_time()


def test_build_nwb_uses_provided_components(monkeypatch):
    """Provided acquisition/trials are added onto the base NWB file, which is
    created with the session's ``timestamps_reference_time``."""
    nwb_file = MagicMock()
    reference = datetime(2026, 12, 4, 6, 28, 18, tzinfo=timezone.utc)
    create_base = MagicMock(return_value=nwb_file)
    monkeypatch.setattr(_pipeline, "create_base_nwb_file", create_base)
    pipeline = _make_pipeline()
    pipeline.build_timestamps_reference_time = MagicMock(return_value=reference)

    acquisition = [
        AcquisitionSeries(
            name="left_lick_time",
            data=np.array([True]),
            timestamps=np.array([1.0]),
            unit="second",
            description="left licks",
        ),
        AcquisitionTable(
            name="Behavior.RawStream",
            data=pd.DataFrame({"x": [1, 2]}),
            description="raw",
        ),
    ]
    trials = _trials_frame()

    result = pipeline.build_nwb(acquisition, trials)

    assert result is nwb_file
    create_base.assert_called_once_with(pipeline.loader.path, timestamps_reference_time=reference)
    # One series + one table added to acquisition; trials rows populated.
    assert nwb_file.add_acquisition.call_count == 2
    assert nwb_file.add_trial.call_count == len(trials)
    # The internal builders are not called when components are supplied.
    pipeline._acquisition_builder.build_acquisition.assert_not_called()
    pipeline._trial_table_builder.build.assert_not_called()


def test_build_nwb_builds_missing_components(monkeypatch):
    """When omitted, acquisition and trials are built from the builders."""
    nwb_file = MagicMock()
    monkeypatch.setattr(_pipeline, "create_base_nwb_file", MagicMock(return_value=nwb_file))
    pipeline = _make_pipeline()
    pipeline.build_timestamps_reference_time = MagicMock()
    pipeline.build_acquisition = MagicMock(return_value=[])
    pipeline.build_trials = MagicMock(return_value=_trials_frame())

    pipeline.build_nwb()

    pipeline.build_acquisition.assert_called_once_with()
    pipeline.build_trials.assert_called_once_with()


def test_write_uses_zarr_io(monkeypatch):
    """``write`` opens ``NWBZarrIO`` in write mode and writes the file."""
    captured = {}

    class _FakeIO:
        """Context-managed stand-in for ``NWBZarrIO``."""

        def __init__(self, path, mode):
            """Record the path and mode."""
            captured["path"] = path
            captured["mode"] = mode

        def __enter__(self):
            """Enter the context."""
            return self

        def __exit__(self, *exc):
            """Exit the context without suppressing exceptions."""
            return False

        def write(self, nwb_file):
            """Record the written file."""
            captured["written"] = nwb_file

    monkeypatch.setattr(_pipeline, "NWBZarrIO", _FakeIO)
    pipeline = _make_pipeline()
    nwb_file = object()

    result = pipeline.write(nwb_file, "out.nwb.zarr")

    assert result is None
    assert captured == {"path": "out.nwb.zarr", "mode": "w", "written": nwb_file}


def test_assemble_quality_control_combines_metrics_into_single_list(monkeypatch):
    """Raw and processed metrics are flattened into one list, every type allowed to fail."""
    captured = {}
    raw1 = SimpleNamespace(tags={"type": "Harp QC Suite"})
    raw2 = SimpleNamespace(tags={"type": "Harp QC Suite"})
    proc1 = SimpleNamespace(tags={"type": "Side Bias"})

    class _FakeRawQC:
        """Raw QC stub returning two sentinel metrics."""

        def run(self, dataset, results_folder):
            """Record args and return raw metrics."""
            captured["raw"] = (dataset, results_folder)
            return [raw1, raw2]

    class _FakeProcessedQC:
        """Processed QC stub returning one sentinel metric."""

        def run(
            self, trials, left, right, results_folder, *, manual_left, manual_right, bias_threshold
        ):
            """Record args and return processed metrics."""
            captured["processed"] = {
                "left": left,
                "right": right,
                "results_folder": results_folder,
                "manual_left": manual_left,
                "manual_right": manual_right,
                "bias_threshold": bias_threshold,
            }
            return [proc1]

    trainer_state = object()
    monkeypatch.setattr(_pipeline, "RawQC", _FakeRawQC)
    monkeypatch.setattr(_pipeline, "ProcessedQC", _FakeProcessedQC)
    monkeypatch.setattr(
        _pipeline,
        "build_quality_control",
        lambda metrics, allow_tag_failures: (metrics, allow_tag_failures),
    )
    monkeypatch.setattr(
        _pipeline, "get_bias_threshold", lambda state: 0.5 if state is trainer_state else None
    )

    pipeline = _make_pipeline()
    pipeline._trainer_state = lambda: trainer_state
    trials = _trials_frame()

    result = pipeline._assemble_quality_control(
        trials,
        np.array([1.0]),
        np.array([2.0]),
        ManualWaterTimes(unaligned=np.array([0.1])),
        ManualWaterTimes(go_cue_aligned=np.array([0.2])),
        "out",
    )

    assert result == ([raw1, raw2, proc1], ["type:Harp QC Suite", "type:Side Bias"])
    assert captured["raw"] == (pipeline.loader.dataset, "out")
    np.testing.assert_array_equal(captured["processed"]["left"], np.array([1.0]))
    np.testing.assert_array_equal(captured["processed"]["right"], np.array([2.0]))
    np.testing.assert_array_equal(captured["processed"]["manual_left"].unaligned, np.array([0.1]))
    np.testing.assert_array_equal(
        captured["processed"]["manual_right"].go_cue_aligned, np.array([0.2])
    )
    # The bias threshold is read from the session's trainer state.
    assert captured["processed"]["bias_threshold"] == 0.5


def test_trainer_state_loads_stream_or_none():
    """The trainer state is the stream's data, or ``None`` when it failed to load."""
    pipeline = _make_pipeline()
    pipeline.loader.dataset = MagicMock()
    node = pipeline.loader.dataset.at.return_value.at.return_value

    node.has_data = True
    assert pipeline._trainer_state() is node.data
    node.load.assert_called_once_with()
    pipeline.loader.dataset.at.assert_called_with("Behavior")
    pipeline.loader.dataset.at.return_value.at.assert_called_with("TrainerState")

    node.has_data = False
    assert pipeline._trainer_state() is None


def test_add_acquisition_series_builds_time_series():
    """``_add_acquisition_series`` adds a ``TimeSeries`` mirroring the model."""
    nwb_file = MagicMock()
    series = AcquisitionSeries(
        name="left_lick_time",
        data=np.array([True, False]),
        timestamps=np.array([1.0, 2.0]),
        unit="second",
        description="left licks",
    )

    Pipeline._add_acquisition_series(nwb_file, series)

    (added,), _ = nwb_file.add_acquisition.call_args
    assert added.name == "left_lick_time"
    assert added.unit == "second"
    np.testing.assert_array_equal(added.timestamps, np.array([1.0, 2.0]))


def test_add_acquisition_table_builds_dynamic_table():
    """``_add_acquisition_table`` resets the timestamp index into a column."""
    nwb_file = MagicMock()
    table = AcquisitionTable(
        name="Behavior.RawStream",
        data=pd.DataFrame({"x": [1, 2], "y": [3, 4]}, index=pd.Index([0.1, 0.2], name="Time")),
        description="raw stream",
    )

    Pipeline._add_acquisition_table(nwb_file, table)

    (added,), _ = nwb_file.add_acquisition.call_args
    assert added.name == "Behavior.RawStream"
    assert added.description == "raw stream"
    assert len(added) == 2
    # The former index is preserved as a ``timestamp`` column, not the row id.
    assert "timestamp" in added.colnames
    assert list(added["timestamp"].data) == [0.1, 0.2]


def test_add_trials_populates_columns_and_rows():
    """Every trials column is registered and described via ``TrialConfig``."""
    nwb_file = MagicMock()
    trials = _trials_frame()

    Pipeline._add_trials(nwb_file, trials)

    added_columns = {
        call.kwargs["name"]: call.kwargs["description"]
        for call in nwb_file.add_trial_column.call_args_list
    }
    # The table has no trial start/stop columns, so every column is an extra one.
    assert set(added_columns) == set(trials.columns)
    assert added_columns["animal_response"] == TrialConfig.column_descriptions()["animal_response"]
    # A column absent from TrialConfig falls back to its own name as description.
    assert added_columns["not_in_model"] == "not_in_model"
    assert nwb_file.add_trial.call_count == 2
    # The DataFrame index is replicated as each trial's NWB id.
    assert [call.kwargs["id"] for call in nwb_file.add_trial.call_args_list] == [0, 1]


def test_add_trials_derives_native_start_and_stop_from_periods():
    """NWB's native trial extent spans the quiescent start to the ITI end.

    An unknown ITI end (no following quiescent period and no ``EndSession``
    timestamp) stays ``NaN`` rather than falling back to an earlier landmark.
    """
    nwb_file = MagicMock()

    Pipeline._add_trials(nwb_file, _trials_frame())

    extents = [
        (call.kwargs["start_time"], call.kwargs["stop_time"])
        for call in nwb_file.add_trial.call_args_list
    ]
    assert extents[0] == (0.0, 1.0)
    assert extents[1][0] == 1.0 and np.isnan(extents[1][1])


def test_add_trials_describes_native_start_and_stop():
    """The native start/stop columns describe their reference points."""
    nwb_file = MagicMock()

    Pipeline._add_trials(nwb_file, _trials_frame())

    assert "quiescent_start_time" in nwb_file.trials.start_time.description
    assert "ITI_stop_time" in nwb_file.trials.stop_time.description


def test_add_trials_skips_frame_without_period_columns():
    """A table missing the columns the trial extent is derived from adds nothing."""
    nwb_file = MagicMock()

    Pipeline._add_trials(nwb_file, pd.DataFrame({"animal_response": [0, 1]}))

    nwb_file.add_trial_column.assert_not_called()
    nwb_file.add_trial.assert_not_called()


def test_add_trials_skips_empty_frame():
    """An empty trials table adds nothing."""
    nwb_file = MagicMock()

    Pipeline._add_trials(nwb_file, pd.DataFrame())

    nwb_file.add_trial_column.assert_not_called()
    nwb_file.add_trial.assert_not_called()


def test_add_trials_skips_when_time_columns_missing():
    """A table lacking start/stop time columns is skipped."""
    nwb_file = MagicMock()
    trials = pd.DataFrame({"animal_response": [0, 1]})

    Pipeline._add_trials(nwb_file, trials)

    nwb_file.add_trial_column.assert_not_called()
    nwb_file.add_trial.assert_not_called()


def test_manual_water_times_splits_annotations_by_alignment():
    """Each side's experimenter water is read back split by go-cue alignment."""
    nwb_file = MagicMock()
    nwb_file.acquisition = {
        "left_reward_delivery_time": _FakeSeries(
            np.array(["manual", "earned", "manual", "manual_go_cue_aligned"]),
            np.array([0.1, 0.2, 0.3, 0.4]),
        ),
        "right_reward_delivery_time": _FakeSeries(np.array(["auto"]), np.array([0.5])),
    }

    left, right = Pipeline._manual_water_times(nwb_file)

    np.testing.assert_array_equal(left.unaligned, np.array([0.1, 0.3]))
    np.testing.assert_array_equal(left.go_cue_aligned, np.array([0.4]))
    assert right.unaligned.size == 0
    assert right.go_cue_aligned.size == 0


def test_read_processed_inputs_reads_from_nwb():
    """The trials table, lick times, and manual-water times are read from the NWB."""
    trials = _trials_frame()
    fake_nwb = MagicMock()
    fake_nwb.trials.to_dataframe.return_value = trials
    fake_nwb.acquisition = {
        "left_lick_time": _FakeSeries(np.array([True]), np.array([1.0])),
        "right_lick_time": _FakeSeries(np.array([True, True]), np.array([2.0, 2.5])),
        "left_reward_delivery_time": _FakeSeries(
            np.array(["manual", "earned"]), np.array([0.1, 0.2])
        ),
        "right_reward_delivery_time": _FakeSeries(
            np.array(["manual_go_cue_aligned"]), np.array([0.3])
        ),
    }

    pipeline = _make_pipeline()

    got_trials, left, right, manual_left, manual_right = pipeline._read_processed_inputs(fake_nwb)

    assert got_trials is trials
    np.testing.assert_array_equal(left, np.array([1.0]))
    np.testing.assert_array_equal(right, np.array([2.0, 2.5]))
    np.testing.assert_array_equal(manual_left.unaligned, np.array([0.1]))
    np.testing.assert_array_equal(manual_right.go_cue_aligned, np.array([0.3]))


def test_run_nwb_writes_nwb_and_processing(tmp_path, monkeypatch):
    """``run_nwb`` writes the NWB store and a valid ``processing.json``."""
    for name in ("PIPELINE_URL", "PIPELINE_VERSION", "PIPELINE_NAME"):
        monkeypatch.delenv(name, raising=False)
    pipeline = _make_pipeline()
    acquisition = ["entry"]
    trials = _trials_frame()
    nwb_file = object()

    pipeline.build_acquisition = MagicMock(return_value=acquisition)
    pipeline.build_trials = MagicMock(return_value=trials)
    pipeline.build_nwb = MagicMock(return_value=nwb_file)
    pipeline.write = MagicMock()

    result = pipeline.run_nwb(str(tmp_path))

    assert result is nwb_file
    pipeline.build_nwb.assert_called_once_with(acquisition, trials)
    pipeline.write.assert_called_once_with(nwb_file, tmp_path / "behavior.nwb.zarr")
    # processing.json is written and round-trips through the schema.
    processing_json = tmp_path / "processing.json"
    assert processing_json.exists()
    loaded = Processing.model_validate_json(processing_json.read_text())
    assert loaded.data_processes[0].process_type == ProcessName.PIPELINE
    # The data process and the top-level pipeline are linked by name.
    assert loaded.data_processes[0].pipeline_name == "dynamic-foraging-processing-pipeline"
    assert [p.name for p in loaded.pipelines] == ["dynamic-foraging-processing-pipeline"]
    assert loaded.pipelines[0].version == _pipeline._PACKAGE_VERSION
    assert loaded.pipelines[0].url == _pipeline._CODE_URL


def test_write_processing_uses_pipeline_env_overrides(tmp_path, monkeypatch):
    """The pipeline ``Code`` url/version/name come from the ``PIPELINE_*`` env vars."""
    monkeypatch.setenv("PIPELINE_URL", "https://codeocean.example/capsule/123")
    monkeypatch.setenv("PIPELINE_VERSION", "4.5.6")
    monkeypatch.setenv("PIPELINE_NAME", "code-ocean-pipeline")
    pipeline = _make_pipeline()

    pipeline._write_processing(
        str(tmp_path),
        datetime(2024, 1, 1, tzinfo=timezone.utc),
        datetime(2024, 1, 2, tzinfo=timezone.utc),
    )

    loaded = Processing.model_validate_json((tmp_path / "processing.json").read_text())
    assert loaded.pipelines[0].url == "https://codeocean.example/capsule/123"
    assert loaded.pipelines[0].version == "4.5.6"
    assert loaded.pipelines[0].name == "code-ocean-pipeline"
    # The data process link follows the renamed pipeline.
    assert loaded.data_processes[0].pipeline_name == "code-ocean-pipeline"
    # The data process code still records the package defaults.
    assert loaded.data_processes[0].code.url == _pipeline._CODE_URL
    assert loaded.data_processes[0].code.version == _pipeline._PACKAGE_VERSION


def test_write_processing_records_input_data_from_loader_path(tmp_path, monkeypatch):
    """``_write_processing`` records the loader file stem as the pipeline ``input_data``."""
    for name in ("PIPELINE_URL", "PIPELINE_VERSION", "PIPELINE_NAME"):
        monkeypatch.delenv(name, raising=False)
    pipeline = _make_pipeline()
    pipeline.loader.path = Path("some/dir/my_session.json")
    start = datetime(2024, 1, 1, tzinfo=timezone.utc)
    end = datetime(2024, 1, 2, tzinfo=timezone.utc)

    pipeline._write_processing(str(tmp_path), start, end)

    loaded = Processing.model_validate_json((tmp_path / "processing.json").read_text())
    input_data = loaded.pipelines[0].input_data
    assert [asset.name for asset in input_data] == ["my_session"]


def test_run_qc_writes_quality_control(tmp_path):
    """``run_qc`` reads the NWB, assembles into a subfolder, and writes the JSON."""
    pipeline = _make_pipeline()
    nwb_file = object()
    inputs = (
        _trials_frame(),
        np.array([1.0]),
        np.array([2.0]),
        np.array([0.1]),
        np.array([0.2]),
    )
    quality_control = MagicMock()

    pipeline._read_processed_inputs = MagicMock(return_value=inputs)
    pipeline._assemble_quality_control = MagicMock(return_value=quality_control)

    result = pipeline.run_qc(nwb_file, str(tmp_path), folder_directory="plots")

    assert result is quality_control
    pipeline._read_processed_inputs.assert_called_once_with(nwb_file)
    # Figure assets go to output_path / folder_directory, which is created.
    artifacts_dir = tmp_path / "plots"
    assert artifacts_dir.is_dir()
    args = pipeline._assemble_quality_control.call_args.args
    # The read inputs are forwarded unchanged (same objects), then the folder.
    assert [args[i] is inputs[i] for i in range(5)] == [True] * 5
    assert args[5] == str(artifacts_dir)
    quality_control.write_standard_file.assert_called_once_with(output_directory=Path(tmp_path))


def test_run_nwb_without_output_skips_writes():
    """``run_nwb`` returns the NWB file and touches no disk when no path is given."""
    pipeline = _make_pipeline()
    nwb_file = object()

    pipeline.build_acquisition = MagicMock(return_value=["entry"])
    pipeline.build_trials = MagicMock(return_value=_trials_frame())
    pipeline.build_nwb = MagicMock(return_value=nwb_file)
    pipeline.write = MagicMock()
    pipeline._write_processing = MagicMock()

    result = pipeline.run_nwb()

    assert result is nwb_file
    pipeline.write.assert_not_called()
    pipeline._write_processing.assert_not_called()


def test_run_qc_without_output_skips_write():
    """``run_qc`` assembles with no results folder and skips the JSON write."""
    pipeline = _make_pipeline()
    nwb_file = object()
    inputs = (
        _trials_frame(),
        np.array([1.0]),
        np.array([2.0]),
        np.array([]),
        np.array([]),
    )
    quality_control = MagicMock()

    pipeline._read_processed_inputs = MagicMock(return_value=inputs)
    pipeline._assemble_quality_control = MagicMock(return_value=quality_control)

    result = pipeline.run_qc(nwb_file)

    assert result is quality_control
    pipeline._read_processed_inputs.assert_called_once_with(nwb_file)
    # No output_path -> results_folder is None and nothing is written.
    assert pipeline._assemble_quality_control.call_args.args[5] is None
    quality_control.write_standard_file.assert_not_called()
