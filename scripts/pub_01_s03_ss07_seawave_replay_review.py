"""Summarize immutable D27 replay and backend diagnostics on 2203; no models."""
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

ROOT = Path("/sata5/fanyu/auditory_simulation_m6a/pub_01/s03_seawave_seen_reference_20261106")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def main():
    folder = ROOT / "coordinator_full_replay_v01"
    end = read(folder / "COMPLETED.json")
    exit_record = read(ROOT / "COORDINATOR_FULL_REPLAY_EXIT_20261118.json")
    assert exit_record["exit_code"] == 0 and exit_record["observed_kernel_exit"]
    assert exit_record["worker"] == end["process"]
    assert end["execution_completed"] and end["total_blocks"] == 4512
    assert end["actual_counts"]["formal_checkpoints_decoded"] == 150
    assert end["actual_counts"]["physical_record_passes"] == 294
    rows, errors = [], []
    for c in end["cases"]:
        p = folder / c["receipt"]
        assert sha(p) == c["sha256"]
        d = read(p)
        assert (d["seed"], d["stage"]) == (c["seed"], c["stage"])
        people = defaultdict(list)
        for b in d["blocks"]:
            assert all(math.isfinite(b[mode][m]) for mode in ("expected", "observed") for m in ("r", "MSE"))
            assert b["strict_passed"] == all(b["errors"][m] <= 1e-4 for m in ("r", "MSE"))
            people[b["subject"]].append(b)
            if not b["strict_passed"]:
                errors.append(dict(seed=c["seed"], stage=c["stage"], **b))
        assert len(d["blocks"]) == 752 and len(people) == 49
        row = {k:d[k] for k in ("seed", "stage", "strict_passed")}
        for mode in ("expected", "observed"):
            row[mode] = {m:math.fsum(math.fsum(b[mode][m] for b in blocks)/len(blocks)
                                     for blocks in people.values())/49 for m in ("r", "MSE")}
        row["delta"] = {m:row["observed"][m]-row["expected"][m] for m in ("r", "MSE")}
        row["max_block_errors"] = {m:max(b["errors"][m] for b in d["blocks"]) for m in ("r", "MSE")}
        rows.append(row)
    assert len(rows) == 6 and errors == end["failed_blocks"] and len(errors) == 5
    assert not end["strict_all_metrics_passed"]
    backend = read(ROOT / "COORDINATOR_BACKEND_CHECK_20261118.json")
    assert backend["full_replay_sha256"] == sha(folder / "COMPLETED.json")
    assert backend["execution_completed"] and not backend["changed_tolerance"]
    assert (backend["selected_models"], backend["full_record_backend_passes"]) == (4, 12)
    maxima = {}
    for mode in ("native_cpu", "native_cuda_tf32", "native_cuda_fp32"):
        entries = [e for row in backend["rows"] for e in row["modes"][mode]]
        assert len(entries) == 5
        maxima[mode] = {field:{m:max(abs(e[field][m]) for e in entries) for m in ("r", "MSE")}
                        for field in ("delta_from_saved", "delta_from_independent_CPU")}
    result = dict(
        UTC=datetime.now(timezone.utc).isoformat(), review_completed=True,
        original_strict_numerical_gate="FAIL_PRESERVED", acceptance="PASS_WITH_LIMITATIONS",
        parent_consistency="PASS", scientific_goal_achieved=False,
        cases=rows, failed_blocks=errors,
        overall={stage:{mode:{m:math.fsum(x[mode][m] for x in rows if x["stage"] == stage)/3
                              for m in ("r", "MSE")} for mode in ("expected", "observed", "delta")}
                 for stage in ("initial", "personal")},
        backend_maxima=maxima,
        inference="All five failures are reproduced by native CPU and removed when using the original CUDA cuDNN TF32 setting; native CUDA FP32 agrees with independent CPU on these blocks. This isolates backend precision for the five inspected discrepancies, not all possible errors.",
        limitations=["Original 1e-4 per-block strict gate still failed; never widened or rewritten.",
                     "Repeated development VAL, TRAIN-seen participants, personal adaptation and differing method costs.",
                     "Backend diagnostic covers only the four pairs containing the five failed blocks.",
                     "No independent generalization, new framework superiority, or SOTA claim."],
        full_replay_cost={k:end[k] for k in ("actual_counts", "CPU_seconds", "wall_seconds")},
        backend_cost={k:backend[k] for k in ("model_calls", "EEG_sample_time_presentations", "CPU_seconds", "wall_seconds")},
        source_sha256=sha(Path(__file__)),
        evidence_sha256={str(p):sha(p) for p in (folder/"COMPLETED.json", ROOT/"COORDINATOR_FULL_REPLAY_EXIT_20261118.json", ROOT/"COORDINATOR_BACKEND_CHECK_20261118.json")},
        new_fits=0, new_optimizer_updates=0, new_test_reads=0)
    with (ROOT / "COORDINATOR_REPLAY_REVIEW_20261118.json").open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps({k:result[k] for k in ("review_completed", "original_strict_numerical_gate", "acceptance", "overall", "backend_maxima")}))


if __name__ == "__main__":
    main()
