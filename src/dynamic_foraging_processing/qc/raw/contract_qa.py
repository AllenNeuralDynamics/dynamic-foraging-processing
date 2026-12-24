"""Run the dynamic foraging contract QA and convert its results to ``QCMetric`` objects.

The dynamic foraging contract QA (Harp devices, cameras, CSV streams, the data
contract, and task-specific checks) is provided by
``aind_behavior_dynamic_foraging.data_qc.make_qc_runner``. This module runs that
runner over a dataset, writes the results with ``contraqctor``'s
``write_results``, and converts them with
``aind_contraqctor_to_schema_export.results_folder_to_metrics``, shared with VR
foraging and FIP: ``contraqctor``'s own export, plus unique metric names, the
result message in each description, and ``{"type": "Harp QC Suite", "group":
<group>}`` tags.
"""

import tempfile
import typing as t
from pathlib import Path

from aind_behavior_dynamic_foraging.data_qc.suite import make_qc_runner
from aind_contraqctor_to_schema_export import results_folder_to_metrics
from aind_data_schema.core.quality_control import QCMetric
from contraqctor import contract
from contraqctor.qc.results import write_results

__all__ = ["RAW_QC_FOLDER", "contract_qc_metrics"]

#: Subfolder of the QC figure folder that holds ``contraqctor``'s results folder
#: (``results.json`` plus ``assets/``).
RAW_QC_FOLDER = "raw_qc"


def contract_qc_metrics(
    dataset: contract.Dataset, results_folder: t.Optional[str] = None
) -> t.List[QCMetric]:
    """Run the dynamic foraging contract QA over a dataset and convert results.

    Parameters
    ----------
    dataset : contraqctor.contract.Dataset
        A dynamic foraging dataset (e.g. ``RawDataLoader.dataset``).
    results_folder : str, optional
        The QC figure folder. ``contraqctor``'s results are written to
        ``results_folder / "raw_qc"``, and ``quality_control.json`` is assumed to
        sit in the parent of ``results_folder`` (as written by
        ``Pipeline.run_qc``), so metric references resolve from it. If ``None``,
        the results go to a temporary folder and references are dropped.

    Returns
    -------
    list of QCMetric
        Converted QA metrics for every suite the runner wires up.
    """
    results = make_qc_runner(dataset).run_all()
    if results_folder is None:
        with tempfile.TemporaryDirectory() as tmp:
            metrics = _convert(results, dataset, Path(tmp) / "qc")
        return [metric.model_copy(update={"reference": None}) for metric in metrics]
    return _convert(results, dataset, Path(results_folder))


def _convert(
    results: t.Mapping[t.Optional[str], t.Sequence[t.Any]],
    dataset: contract.Dataset,
    results_folder: Path,
) -> t.List[QCMetric]:
    """Write ``results`` under ``results_folder`` and convert them to metrics.

    Parameters
    ----------
    results : mapping of str to sequence of contraqctor.qc.Result
        Results by group, as returned by ``Runner.run_all``.
    dataset : contraqctor.contract.Dataset
        The dataset the results were computed on.
    results_folder : pathlib.Path
        The QC figure folder; ``quality_control.json`` sits in its parent.

    Returns
    -------
    list of QCMetric
        One metric per non-skipped result.
    """
    raw_qc_path = write_results(results, results_folder / RAW_QC_FOLDER, dataset=dataset)
    return results_folder_to_metrics(raw_qc_path, results_folder.parent / "quality_control.json")
