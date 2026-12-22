#!/usr/bin/env python3
"""Run the same G1–G6 and optional INT search workloads with two golx builds and check their outputs."""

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


def int_cases(work):
    for name, rule, width, sym in (
        ("I1_ship_tLife", "B3/S2-i34q", "8", "even"),
        ("I2_ship_semiexp", "B2e3-jnqr8/S234cijrty", "9", "c1"),
        ("I3_ship_B2a", "B2-a3/S12", "9", "c1"),
    ):
        yield name, ["ship", "--rule", rule, "-v", "c/3", "-w", width, "-x", width,
                     "--sym", sym, "--max-solutions", "0"]
    for name, rule, size, changed, limit in (
        ("I4_drifter_tLife", "B3/S2-i34q", 5, 6, 0),
        ("I5_drifter_semiexp", "B2e3-jnqr8/S234cijrty", 2, 4, 12),
        ("I6_drifter_B3", "B3/S2-i3", 5, 6, 0),
    ):
        seed = work / f"{name}.txt"
        seed.write_text(f"c{changed}\nh{size}\nw{size}\nskipstable\nskipfizzle\nnopics\n"
                        "r40 40\nooo\n.1.\nooo!\n\n", encoding="ascii")
        yield name, ["react", "--rule", rule, "--mode", "drifter", "--classic", "--input",
                     str(seed), "--complete", "0", "--max-outcomes", str(limit)]


def measure(binary, command, args, output):
    backend = [] if command[0] == "ship" else ["--backend", args.backend]
    cmd = [str(binary), *command, *backend, "--threads", str(args.threads), "--json", str(output)]
    start = time.perf_counter()
    run = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                         errors="replace", timeout=1800)
    wall = time.perf_counter() - start
    if run.returncode or not output.is_file():
        raise RuntimeError(f"Command failed {cmd}\n{run.stdout}\n{run.stderr}")
    fields = dict(re.findall(r"\b(\w+)=(\S+)", run.stdout.splitlines()[0]))
    actual_backend = "cpu" if command[0] == "ship" else fields.get("backend")
    if actual_backend != args.backend or fields.get("threads") != str(args.threads):
        raise RuntimeError(f"Unexpected backend or thread count\n{run.stdout}\n{run.stderr}")
    data = json.loads(output.read_text(encoding="utf-8"))
    if command[0] == "soup":
        elapsed = data.pop("elapsed_sec")
        del data["soups_per_sec"]
        result = data
    elif command[0] in {"ship", "react"}:
        elapsed = float(fields["elapsed"].rstrip("s"))
        stats = dict(re.findall(r"\b(\w+)=(\S+)", run.stdout.splitlines()[1]))
        result = {"records": data, "stats": stats}
        if command[0] == "ship":
            if stats["exhausted"] != "true":
                raise RuntimeError(f"Incomplete search\n{run.stdout}\n{run.stderr}")
            result["partial"] = run.stdout.splitlines()[2:]
        elif stats["exhausted"] != "true" and len(data) != int(command[-1]):
            raise RuntimeError(f"Unexpected search termination\n{run.stdout}\n{run.stderr}")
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
    for trial in range(-args.warmup, args.trials):
        order = ("after", "before") if trial > 0 and trial % 2 else ("before", "after")
        for side in order:
            output = work / f"{name}_{side}_{trial}.json"
            result, timing = measure(getattr(args, side), command, args, output)
            if reference is None:
                reference = result
            elif result != reference:
                keys = sorted(k for k in reference.keys() | result.keys()
                              if k not in reference or k not in result or reference[k] != result[k])
                raise RuntimeError(f"{name} {side} run {trial + 1} differs from initial baseline in {keys}")
            if trial >= 0:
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


def check_speedups(report):
    """Check the revision speed targets. Independent correctness tests are still required."""
    entries = {name.split("_")[0]: case for name, case in report["cases"].items()}
    names = [f"G{i}" for i in range(1, 7)]
    if not all(name in entries for name in names) or report["quick"] or not report.get("warmup"):
        raise ValueError("Speed targets require the full G1-G6 suite and a warm-up")
    if any(len(entries[name]["trials"][side]) < 5 for name in names for side in ("before", "after")):
        raise ValueError("Speed targets require at least five timed pairs")
    gpu = report["backend"] == "gpu"
    # A 5% time regression corresponds to a speedup of 1 / 1.05.
    limits = [5, 6, 10, 6, 15, 10] if gpu else [1.5] + [1 / 1.05] * 5
    values = [entries[name]["engine_s"]["speedup"] for name in names]
    mean = statistics.geometric_mean(values)
    minimum = 8 if gpu else 2
    missed = [name for name, speed, limit in zip(names, values, limits) if speed < limit]
    if mean < minimum:
        missed.append("geometric mean")
    print(f"Engine geometric mean {mean:.3f}x (target {minimum}x)")
    if missed:
        print("Below target for " + ", ".join(missed))
    return not missed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--backend", choices=["cpu", "gpu"], required=True)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=0, help="Extra untimed pairs per workload")
    parser.add_argument("--cases", nargs="+", choices=[f"{k}{i}" for k in "GI" for i in range(1, 7)],
                        help="Default G1 to G6. I1 to I6 exercise single-thread CPU ship and react.")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--require-speedups", action="store_true",
                        help="Check full G1-G6 revision speed targets after saving all results")
    parser.add_argument("--report", type=Path, help="Save raw timings and medians as JSON")
    args = parser.parse_args()
    if args.threads < 1 or args.trials < 1:
        parser.error("threads and trials must be positive")
    if args.warmup < 0:
        parser.error("warmup must be nonnegative")
    include_int = any(k.startswith("I") for k in args.cases or [])
    if include_int and (args.backend != "cpu" or args.threads != 1):
        parser.error("I1 to I6 require --backend cpu --threads 1 for consistent search order")
    if args.require_speedups:
        if args.quick or args.warmup < 1 or args.trials < 5:
            parser.error("--require-speedups needs full runs, --warmup >= 1 and --trials >= 5")
        if args.cases and not all(f"G{i}" in args.cases for i in range(1, 7)):
            parser.error("--require-speedups needs all six G cases")
    args.before = args.before.resolve(strict=True)
    args.after = args.after.resolve(strict=True)
    report = {"before": str(args.before), "after": str(args.after), "backend": args.backend,
              "threads": args.threads, "quick": args.quick, "warmup": args.warmup, "cases": {}}
    print(f"{'Workload':26}  Before s     After s    Engine      Wall   Results", flush=True)
    with tempfile.TemporaryDirectory(prefix="golx-compare-") as tmp:
        work = Path(tmp)
        workloads = list(cases(args.quick, work))
        if include_int:
            workloads.extend(int_cases(work))
        for name, command in workloads:
            if not args.cases or name.split("_")[0] in args.cases:
                report["cases"][name] = compare(name, command, args, work)
                if args.report:
                    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.require_speedups and not check_speedups(report):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
