"""Optional operator-started login-side continuation for clusters without requeue."""
import argparse
import getpass
import os
import re
import subprocess
import time

from .phases import PHASES
from .storage import checked, fingerprint, lock, publish, read
from .worker import Run, array_count


def queued(invoke):
    # Query the user's live queue rather than referring to expired job IDs.
    result = invoke(["squeue", "--noheader", "--array", "--user", getpass.getuser(), "--format", "%i"],
                    check=True, text=True, capture_output=True)
    return set(result.stdout.split())


def cycle(run, phase, initial, invoke=subprocess.run):
    plan = read(run.plan_path(phase))
    options = plan["identity"]["options"]
    pending = False
    live = queued(invoke)
    for task in range(array_count(plan)):
        receipt = run.receipt(phase, task)
        key = dict(plan=fingerprint(plan), task=task)
        # Worker owns the task lock throughout calculation. A live worker can be skipped.
        try:
            with lock(run.control(phase).with_suffix(".lock")), lock(
                    receipt.with_suffix(".lock"), blocking=False):
                if run.state(phase) != "active":
                    return False
                if not receipt.exists():
                    pending |= f"{initial}_{task}" in live
                    continue
                stamp = checked(receipt, key)
                if stamp["state"] in ("done", "failed", "retry_limit", "cancelled", "paused", "stopped"):
                    continue
                job = stamp.get("successor", stamp["job"])
                if job in live:
                    pending = True
                    continue
                if stamp["state"] != "walltime":
                    continue
                if (stamp["no_progress"] >= options["max_no_progress"]
                        or stamp["continuations"] >= options["max_continuations"]):
                    publish(receipt, key, dict(stamp, state="retry_limit"))
                    continue
                # Never repeat an ambiguous request if the controller dies during sbatch.
                publish(receipt, key, dict(stamp, state="submission_pending_confirmation"))
                response = invoke(["sbatch", "--parsable", "--export=ALL,EXP09_CONTINUATION=external",
                                   f"--job-name=exp09-continue-{run.name}-{phase}", "--dependency=singleton",
                                   f"--array={task}", "slurm/job.sh", phase, run.name],
                                  text=True, capture_output=True, check=False)
                if response.returncode or not re.fullmatch(r"[0-9]+(?:;[^\s;]+)?",
                                                          response.stdout.strip()):
                    raise RuntimeError(f"Continuation not confirmed for task {task}: {response.stderr}")
                next_id = response.stdout.strip().split(";")[0]
                publish(receipt, key, dict(stamp, state="external_queued",
                                          successor=f"{next_id}_{task}",
                                          continuations=stamp["continuations"] + 1))
                pending = True
        except BlockingIOError:
            pending = True
    return pending


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=PHASES)
    parser.add_argument("run")
    parser.add_argument("initial_array")
    args = parser.parse_args()
    if not args.initial_array.isdecimal() or "SLURM_JOB_ID" in os.environ:
        parser.error("Run on the login node with the manually submitted initial array ID")
    run = Run(args.run)
    with lock(run.directory(args.phase) / "controller.lock", blocking=False):
        while run.state(args.phase) == "active" and cycle(run, args.phase, args.initial_array):
            time.sleep(30)


if __name__ == "__main__":
    main()
