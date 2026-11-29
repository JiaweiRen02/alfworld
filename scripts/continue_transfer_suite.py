"""Complete interrupted frozen transfer jobs with a larger input context budget."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import threading

from alfworld.continual.logging import write_json
from alfworld.continual.transfer import continuation_rows, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous-suite", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-input-tokens", type=int, required=True)
    parser.add_argument("--devices", nargs="+", default=["cuda:0"])
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if len(set(args.devices)) != len(args.devices):
        parser.error("Devices must be unique")
    previous, output = Path(args.previous_suite).resolve(), Path(args.output_dir).resolve()
    original = json.loads((previous / "launch.json").read_text())
    plans = []
    for old in original:
        if old["status"] != "failed":
            continue
        relative = old["relative_output"]
        parent = previous / relative
        prov = json.loads((parent / "provenance.json").read_text())
        device = args.devices[len(plans) % len(args.devices)]
        prepared = prepare(prov["source_run"], output / relative, source_position=old["position"],
                           target_task=old["task"], device=device, max_input_tokens=args.max_input_tokens)
        rows, continuation = continuation_rows(parent, *prepared)
        command = [sys.executable, "-u", "-m", "alfworld.continual.transfer",
                   "--source-run", prov["source_run"], "--source-position", str(old["position"]),
                   "--target-task", old["task"], "--device", device,
                   "--output-dir", str(output / relative), "--continue-from", str(parent),
                   "--max-input-tokens", str(args.max_input_tokens)]
        plans.append({"position": old["position"], "method": old["method"], "task": old["task"],
                      "relative_output": relative, "command": command, "device": device,
                      "status": "queued", "max_input_tokens": args.max_input_tokens,
                      "test_episodes": len(prepared[1]["episodes"]),
                      "remaining_episodes": len(prepared[1]["episodes"]) - len(rows),
                      "continuation": continuation})
    if not plans:
        parser.error("No failed jobs to continue")
    if args.prepare_only:
        print(json.dumps(plans, indent=2))
        return
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "launch.json", plans)
    lock = threading.Lock()

    def worker(device):
        for plan in [p for p in plans if p["device"] == device]:
            label = plan["relative_output"]
            try:
                with (output / (label.replace("/", "-") + ".log")).open("w") as log:
                    process = subprocess.Popen(plan["command"], stdout=log, stderr=subprocess.STDOUT)
                    with lock:
                        plan.update(status="running", pid=process.pid,
                                    started_at=datetime.now(timezone.utc).isoformat())
                        write_json(output / "launch.json", plans)
                        print(f"Continuing {label}: {plan['remaining_episodes']} episodes on {device}", flush=True)
                    code = process.wait()
                with lock:
                    plan.update(status="completed" if code == 0 else "failed", returncode=code,
                                finished_at=datetime.now(timezone.utc).isoformat())
                    if code == 0:
                        plan["summary"] = json.loads((output / label / "summary.json").read_text())
                    write_json(output / "launch.json", plans)
                    print(f"Finished {label}: {plan['status']}", flush=True)
            except Exception as exc:
                with lock:
                    plan.update(status="failed", error=str(exc))
                    write_json(output / "launch.json", plans)
                    print(f"Failed {label}: {exc}", flush=True)

    with ThreadPoolExecutor(max_workers=len(args.devices)) as pool:
        for future in [pool.submit(worker, device) for device in args.devices]:
            future.result()
    replacements = {p["relative_output"]: p for p in plans}
    combined = []
    for old in original:
        replacement = replacements.get(old["relative_output"])
        plan = replacement or old
        evaluation = (output if replacement else previous) / old["relative_output"]
        summary = evaluation / "summary.json"
        combined.append({"position": old["position"], "method": old["method"], "task": old["task"],
                         "status": plan["status"], "evaluation_dir": str(evaluation),
                         "max_input_tokens": args.max_input_tokens if replacement else
                             json.loads((evaluation / "config.json").read_text())["model"]["max_input_tokens"],
                         "summary": json.loads(summary.read_text()) if summary.exists() else None})
    write_json(output / "combined_results.json", combined)
    sys.exit(0 if all(p["status"] == "completed" for p in plans) else 1)


if __name__ == "__main__":
    main()
