"""Tests for ``dynamic_foraging_processing.qc.raw.contract_qa``."""

import pytest
from contraqctor import qc as cqc

from dynamic_foraging_processing.qc.raw import contract_qa as _contract_qa

FW_TEST = "test_fw_version_matches_reader"


class _FakeRunner:
    """Stand-in runner returning a fixed grouped-results dict."""

    def run_all(self):
        """Return a passing result plus a passing and a warning firmware check."""
        return {
            "grp": [cqc.Result(cqc.Status.PASSED, True, "t", "S", message="ok")],
            "HarpClockGenerator": [cqc.Result(cqc.Status.PASSED, True, FW_TEST, "S")],
            "HarpEnvironmentSensor": [cqc.Result(cqc.Status.WARNING, False, FW_TEST, "S")],
        }


@pytest.fixture
def fake_runner(monkeypatch):
    """Replace the dynamic foraging runner with ``_FakeRunner``."""
    monkeypatch.setattr(_contract_qa, "make_qc_runner", lambda dataset: _FakeRunner())


def test_contract_qc_metrics_uses_runner(fake_runner, tmp_path):
    """``contract_qc_metrics`` runs the runner and converts every result."""
    results_folder = tmp_path / "qc"
    metrics = _contract_qa.contract_qc_metrics(dataset=object(), results_folder=str(results_folder))
    assert [m.tags["group"] for m in metrics] == [
        "grp",
        "HarpClockGenerator",
        "HarpEnvironmentSensor",
    ]
    assert all(FW_TEST in m.name for m in metrics[1:])
    assert len({m.name for m in metrics}) == len(metrics)
    assert metrics[0].tags == {"type": "Harp QC Suite", "group": "grp"}
    assert metrics[0].status_history[0].status == "Pass"
    assert metrics[0].description.endswith("Message: ok")
    # A warning is reported as Pass, tagged so it can still be found.
    assert metrics[2].status_history[0].status == "Pass"
    assert metrics[2].tags["contraqctor_status"] == "warning"
    assert (results_folder / _contract_qa.RAW_QC_FOLDER / "results.json").is_file()


def test_contract_qc_metrics_without_folder_drops_references(fake_runner):
    """With no results folder, the results go to a temporary folder and references are dropped."""
    metrics = _contract_qa.contract_qc_metrics(dataset=object())
    assert len(metrics) == 3
    assert all(m.reference is None for m in metrics)
