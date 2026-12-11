"""Run the two saved legacy policies through the existing 500-episode evaluator."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "evaluation_results" / "report_revisions_20261210"
SC2_PATH = Path("E:/BattleNet/StarCraft II")
CASES = (
    (
        "mappo_v1",
        "smacv2_terran_5v5_d7_dense_terminal_episodes8_seed1",
        "mappo_v1_update3410_steps1241274_seed10001_episodes500",
    ),
    (
        "mappo_v2",
        "smacv2_terran_5v5_d7_dense_terminal_episodes8_seed1_popart",
        "mappo_v2_update5600_steps2169704_seed10001_episodes500",
    ),
)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    if not (SC2_PATH / "Maps/SMAC_Maps/32x32_flat.SC2Map").is_file():
        raise FileNotFoundError("Required SMAC map is absent from SC2_PATH")
    OUTPUT.mkdir(parents=True, exist_ok=False)
    environment = os.environ.copy()
    environment["SC2PATH"] = str(SC2_PATH)
    environment["PYTHONUNBUFFERED"] = "1"
    # Small recurrent policies benefit from single-thread CPU inference.
    environment["OMP_NUM_THREADS"] = "1"
    environment["MKL_NUM_THREADS"] = "1"
    provenance = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.executable,
        "evaluation_seed": 10001,
        "episodes_per_checkpoint": 500,
        "mode": "checkpoint-only greedy, sequential SC2 environments",
        "sc2_path": str(SC2_PATH),
        "cpu_threads": 1,
        "code_sha256": {
            relative: sha256(ROOT / relative)
            for relative in (
                "src/algo/MAPPO_new/evaluate.py",
                "src/algo/MAPPO_new/checkpoint.py",
                "src/algo/MAPPO_new/actor.py",
                "src/algo/MAPPO_new/runner.py",
                "src/envs/smacv2.py",
                "src/evaluation_metrics.py",
            )
        },
        "runs": [],
    }
    manifest = OUTPUT / "run_manifest.json"

    def save_manifest() -> None:
        manifest.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")

    save_manifest()
    for revision, directory, stem in CASES:
        checkpoint = ROOT / "checkpoints/mappo_new" / directory / "latest.pt"
        result = OUTPUT / f"{stem}.json"
        log = OUTPUT / f"{stem}.log"
        command = [
            sys.executable, "-u", "-m", "src.algo.MAPPO_new.evaluate",
            "--checkpoint-path", str(checkpoint),
            "--episodes", "500", "--evaluation-seed", "10001",
            "--device", "cpu", "--checkpoint-only",
            "--output-json", str(result),
        ]
        run = {
            "revision": revision,
            "checkpoint_path": str(checkpoint),
            "checkpoint_sha256_before": sha256(checkpoint),
            "result_path": str(result),
            "log_path": str(log),
            "command": command,
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "status": "running",
        }
        provenance["runs"].append(run)
        save_manifest()
        print(f"Starting {revision}: 500 greedy episodes. Log: {log}", flush=True)
        started = time.monotonic()
        with log.open("x", encoding="utf-8") as stream:
            completed = subprocess.run(
                command, cwd=ROOT, env=environment,
                stdout=stream, stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
        run["elapsed_seconds"] = time.monotonic() - started
        run["finished_utc"] = datetime.now(timezone.utc).isoformat()
        run["exit_code"] = completed.returncode
        run["checkpoint_sha256_after"] = sha256(checkpoint)
        run["status"] = "completed" if completed.returncode == 0 else "failed"
        save_manifest()
        if completed.returncode != 0:
            raise RuntimeError(f"{revision} evaluation failed; inspect {log}")
        if run["checkpoint_sha256_before"] != run["checkpoint_sha256_after"]:
            raise RuntimeError(f"{revision} checkpoint changed during evaluation")
        payload = json.loads(result.read_text(encoding="utf-8"))
        metrics = payload["metrics"]["checkpoint"]
        if metrics["episodes"] != 500 or len(payload["episode_records"]) != 500:
            raise RuntimeError(f"{revision} did not produce 500 complete episode records")
        run["metrics"] = metrics
        run["checkpoint_update"] = payload["checkpoint_progress"]["completed_update"]
        run["checkpoint_environment_steps"] = payload["checkpoint_progress"]["environment_steps"]
        save_manifest()
        print(f"Finished {revision}: {json.dumps(metrics)}", flush=True)
    provenance["finished_utc"] = datetime.now(timezone.utc).isoformat()
    save_manifest()
    print(f"Both evaluations completed. Manifest: {manifest}", flush=True)


if __name__ == "__main__":
    main()
