import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location("best_params", Path(__file__).parents[2] / "scripts/katib/best_params.py")
best_params = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(best_params)


def make_trial(name, lr, epochs, batch, value=None, state="Succeeded"):
    status = {"conditions": [{"type": "Created", "status": "True"}, {"type": "Running", "status": "False"},
                             {"type": state, "status": "True"}]}
    if value is not None:
        status["observation"] = {"metrics": [{"name": "val_macro_f1", "latest": str(value), "max": str(value), "min": "0.1"}]}
    return {"metadata": {"name": name},
            "spec": {"parameterAssignments": [{"name": "learning_rate", "value": str(lr)},
                                              {"name": "epochs", "value": str(epochs)},
                                              {"name": "batch_size", "value": str(batch)}]},
            "status": status}


EXPERIMENT = {"spec": {"objective": {"objectiveMetricName": "val_macro_f1"}}}


def test_best_trial_is_highest_objective_among_succeeded():
    trials = [make_trial("t1", 1e-4, 5, 32, 0.80), make_trial("t2", 5e-5, 7, 16, 0.86),
              make_trial("t3", 2e-4, 3, 32, 0.95, state="Failed")]   # a failed trial must never win
    best = best_params.best_row(best_params.collect(EXPERIMENT, trials))
    assert best["trial"] == "t2"
    assert {k: best[k] for k in ("lr", "epochs", "batch_size")} == {"lr": 5e-5, "epochs": 7, "batch_size": 16}


def test_types_are_cast_for_submit_training():
    row = best_params.collect(EXPERIMENT, [make_trial("t1", "0.00012345", "6", "32", 0.9)])[0]
    assert isinstance(row["lr"], float) and isinstance(row["epochs"], int) and isinstance(row["batch_size"], int)


def test_trial_without_metric_is_ignored():
    rows = best_params.collect(EXPERIMENT, [make_trial("t1", 1e-4, 5, 32, None), make_trial("t2", 1e-4, 4, 16, 0.7)])
    assert best_params.best_row(rows)["trial"] == "t2"


def test_no_succeeded_trial_exits():
    with pytest.raises(SystemExit):
        best_params.best_row(best_params.collect(EXPERIMENT, [make_trial("t1", 1e-4, 5, 32, 0.9, state="Running")]))


def test_table_marks_best():
    rows = best_params.collect(EXPERIMENT, [make_trial("t1", 1e-4, 5, 32, 0.8), make_trial("t2", 5e-5, 7, 16, 0.86)])
    table = best_params.render_table(rows, "val_macro_f1", "t2")
    marked = [line for line in table.splitlines() if "<- best" in line]
    assert len(marked) == 1 and marked[0].startswith("t2")
