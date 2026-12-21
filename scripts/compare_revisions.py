#!/usr/bin/env python3
"""Run the same G1–G6 workloads with two golx builds and check their outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import statistics
import subprocess
import tempfile
import time

from run_benchmarks import gpu_gun_specs, gpu_soup_specs


def cases(quick, work):
    for name, rule, soups, gens, seed in gpu_soup_specs(quick):
        yield name, ["soup", "--rule", rule, "--sym", "C1", "-n", str(soups),
                     "--max-gen", str(gens), "-s", seed]
    for name, rule, mode, sym, soups, seed, screen, gens, rle in gpu_gun_specs(quick, work):
        command = ["gun", "--rule", rule, "--mode", mode, "--sym", sym,
                   "--screen-gen", str(screen), "--max-gen", str(gens), "--max-solutions", "0"]
        command += ["--input", str(rle)] if rle else ["-n", str(soups), "-s", seed]
        yield name, command


def measure(binary, command, args, output):
    cmd = [str(binary), *command, "--backend", args.backend, "--threads", str(args.threads),
           "--json", str(output)]
    start = time.perf_counter()
    run = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                         errors="replace", timeout=1800)
    wall = time.perf_counter() - start
    if run.returncode or not output.is_file():
        raise RuntimeError(f"Command failed {cmd}\n{run.stdout}\n{run.stderr}")
    fields = dict(re.findall(r"\b(\w+)=(\S+)", run.stdout.splitlines()[0]))
    if fields.get("backend") != args.backend or fields.get("threads") != str(args.threads):
        raise RuntimeError(f"Unexpected backend or thread count\n{run.stdout}\n{run.stderr}")
    data = json.loads(output.read_text(encoding="utf-8"))
    if command[0] == "soup":
        elapsed = data.pop("elapsed_sec")
        del data["soups_per_sec"]
        result = data
    else:
        elapsed = float(fields["elapsed"].rstrip("s"))
        result = {"records": data, "tested": int(fields["tested"]), "screened": int(fields["screened"])}
        if "exhausted=true" not in run.stdout:
            raise RuntimeError(f"Incomplete search\n{run.stdout}\n{run.stderr}")
    if elapsed <= 0:
        raise RuntimeError(f"Invalid timing for {cmd}")
    return result, {"engine_s": elapsed, "wall_s": wall}


def compare(name, command, args, work):
    runs = {"before": [], "after": []}
    reference = None
    for trial in range(args.trials):
        order = ("after", "before") if trial % 2 else ("before", "after")
        for side in order:
            output = work / f"{name}_{side}_{trial}.json"
            result, timing = measure(getattr(args, side), command, args, output)
            if reference is None:
                reference = result
            elif result != reference:
                keys = sorted(k for k in reference.keys() | result.keys()
                              if k not in reference or k not in result or reference[k] != result[k])
                raise RuntimeError(f"{name} {side} trial {trial + 1} differs from before trial 1 in {keys}")
            runs[side].append(timing)
    summary = {"trials": runs}
    for field in ("engine_s", "wall_s"):
        m = {side: statistics.median(t[field] for t in runs[side]) for side in runs}
        m["speedup"] = m["before"] / m["after"]
        summary[field] = m
    engine, wall = summary["engine_s"], summary["wall_s"]
    print(f"{name:26} {engine['before']:9.4f}   {engine['after']:9.4f}   "
          f"{engine['speedup']:6.2f}x   {wall['speedup']:6.2f}x   OK", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--backend", choices=["cpu", "gpu"], required=True)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--cases", nargs="+", choices=[f"G{i}" for i in range(1, 7)])
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--report", type=Path, help="Save raw timings and medians as JSON")
    args = parser.parse_args()
    if args.threads < 1 or args.trials < 1:
        parser.error("threads and trials must be positive")
    args.before = args.before.resolve(strict=True)
    args.after = args.after.resolve(strict=True)
    report = {"before": str(args.before), "after": str(args.after), "backend": args.backend,
              "threads": args.threads, "quick": args.quick, "cases": {}}
    print(f"{'Workload':26}  Before s     After s    Engine      Wall   Results", flush=True)
    with tempfile.TemporaryDirectory(prefix="golx-compare-") as tmp:
        work = Path(tmp)
        for name, command in cases(args.quick, work):
            if not args.cases or name.split("_")[0] in args.cases:
                report["cases"][name] = compare(name, command, args, work)
    if args.report:
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

