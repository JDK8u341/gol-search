#!/usr/bin/env python3
"""
Reproducible controlled benchmark harness for gol_search (golx) vs upstream
baselines (apgmera/apgluxe, ikpx2, dr, drift).

Supports:
  --mode local     : Run benchmarks directly on the current Linux/WSL2 host.
  --mode colab     : Spin up a clean Google Colab VM via `colab` CLI, build golx &
                     baselines, run CTest + verify_results.py + local benchmarks,
                     download results, and always stop the Colab session.
  --mode gpu-bench : Run reproducible CUDA GPU vs CPU & baseline-CUDA benchmarks
                     for `golx soup` and `golx gun`, verified via verify_results.py.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
from pathlib import Path
import platform
import queue
import re
import shutil
import statistics
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple


REPO_ROOT = Path(__file__).resolve().parent.parent
VERIFY_PY = REPO_ROOT / "tests" / "verify_results.py"


def run_cmd(
    cmd: Sequence[str],
    cwd: Optional[Path] = None,
    stdin_text: Optional[str] = None,
    timeout: Optional[int] = None,
    capture: bool = True,
) -> Tuple[int, str, str, float]:
    t0 = time.perf_counter()
    proc = subprocess.run(
        list(cmd),
        cwd=str(cwd) if cwd else None,
        input=stdin_text,
        text=True,
        capture_output=capture,
        timeout=timeout,
        check=False,
    )
    dt = time.perf_counter() - t0
    return proc.returncode, proc.stdout or "", proc.stderr or "", dt


def run_streaming_until_k_matches(
    cmd: Sequence[str],
    pattern: re.Pattern[str],
    target_matches: int = 1,
    cwd: Optional[Path] = None,
    timeout: float = 120.0,
) -> Dict[str, Any]:
    """Run command with non-blocking reader thread until regex matches `target_matches` times or timeout."""
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        list(cmd),
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    q: queue.Queue[Optional[str]] = queue.Queue()

    def _reader() -> None:
        assert proc.stdout is not None
        try:
            for ln in proc.stdout:
                q.put(ln)
        finally:
            q.put(None)

    reader_t = threading.Thread(target=_reader, daemon=True)
    reader_t.start()

    matched_lines: List[str] = []
    first_match_sec: Optional[float] = None
    k_match_sec: Optional[float] = None
    k_match_wall: Optional[float] = None
    seen_rle_header_after_k = False
    lines: List[str] = []
    timed_out = False
    eof = False

    try:
        while not eof:
            now_perf = time.perf_counter()
            if k_match_wall is not None and (now_perf - k_match_wall) >= 0.5:
                proc.terminate()
                break
            rem = timeout - (now_perf - t0)
            if rem <= 0:
                timed_out = True
                proc.terminate()
                break
            try:
                line = q.get(timeout=min(0.05, rem))
            except queue.Empty:
                if proc.poll() is not None and q.empty():
                    break
                continue
            if line is None:
                eof = True
                break
            lines.append(line)
            if k_match_wall is not None:
                stripped = line.strip()
                if stripped.startswith("x = "):
                    seen_rle_header_after_k = True
                elif seen_rle_header_after_k and "!" in stripped:
                    proc.terminate()
                    break
                continue
            if pattern.search(line):
                now = time.perf_counter() - t0
                if first_match_sec is None:
                    first_match_sec = now
                matched_lines.append(line.strip())
                if len(matched_lines) >= target_matches:
                    k_match_sec = now
                    k_match_wall = time.perf_counter()
        try:
            rc = proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            rc = proc.wait()
    finally:
        reader_t.join(timeout=2)
        if proc.stdout:
            proc.stdout.close()

    dt = time.perf_counter() - t0
    return {
        "returncode": rc,
        "elapsed_sec": dt,
        "first_match_sec": first_match_sec,
        "k_match_sec": k_match_sec,
        "matches_found": len(matched_lines),
        "matched_line": matched_lines[-1] if matched_lines else None,
        "timed_out": timed_out,
        "all_output": "".join(lines),
        "output_tail": "".join(lines[-30:]),
    }


def collect_env_info(golx_bin: Path, threads_max: Optional[int] = None) -> Dict[str, Any]:
    nproc = os.cpu_count() or 1
    info: Dict[str, Any] = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "nproc": nproc,
        "threads_max": threads_max if threads_max is not None else min(8, nproc),
    }
    try:
        if shutil.which("lscpu"):
            rc, out, _, _ = run_cmd(["lscpu"])
            if rc == 0:
                info["lscpu"] = out.strip()
                for ln in out.splitlines():
                    if ln.lower().startswith("model name:"):
                        info["cpu_model"] = ln.split(":", 1)[1].strip()
                        break
        elif os.name == "nt":
            if shutil.which("powershell"):
                rc, out, _, _ = run_cmd([
                    "powershell", "-NoProfile", "-Command",
                    "(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name)",
                ])
                if rc == 0 and out.strip():
                    info["cpu_model"] = out.strip()
                rc_m, out_m, _, _ = run_cmd([
                    "powershell", "-NoProfile", "-Command",
                    "[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 2)",
                ])
                if rc_m == 0 and out_m.strip():
                    info["mem_total"] = f"{out_m.strip()} GiB"
            elif shutil.which("wmic"):
                rc, out, _, _ = run_cmd(["wmic", "cpu", "get", "Name", "/value"])
                if rc == 0 and "Name=" in out:
                    info["cpu_model"] = out.split("Name=", 1)[1].strip().splitlines()[0]
        if Path("/proc/meminfo").exists():
            for ln in Path("/proc/meminfo").read_text().splitlines():
                if ln.startswith("MemTotal:"):
                    info["mem_total"] = ln.split(":", 1)[1].strip()
                    break
        if shutil.which("g++"):
            rc, out, _, _ = run_cmd(["g++", "--version"])
            if rc == 0:
                info["gxx_version"] = out.splitlines()[0].strip()
        if shutil.which("clang++"):
            rc, out, _, _ = run_cmd(["clang++", "--version"])
            if rc == 0 and out.splitlines():
                info["clang_version"] = out.splitlines()[0].strip()
        if golx_bin.exists():
            rc, out, _, _ = run_cmd([str(golx_bin), "rule-info", "--rule", "B3/S23"])
            if rc == 0:
                info["golx_rule_info"] = out.strip()
        if shutil.which("nvidia-smi"):
            rc, out, _, _ = run_cmd([
                "nvidia-smi",
                "--query-gpu=name,driver_version,compute_cap,memory.total",
                "--format=csv,noheader",
            ])
            if rc == 0 and out.strip():
                info["gpu"] = out.strip()
                parts = [p.strip() for p in out.strip().splitlines()[0].split(",")]
                if len(parts) >= 4:
                    info["gpu_details"] = {
                        "name": parts[0],
                        "driver_version": parts[1],
                        "compute_cap": parts[2],
                        "memory_total": parts[3],
                    }
        if shutil.which("nvcc"):
            rc, out, _, _ = run_cmd(["nvcc", "--version"])
            if rc == 0 and out.strip():
                info["nvcc_version"] = " | ".join(ln.strip() for ln in out.strip().splitlines() if ln.strip())
    except OSError as exc:
        info["env_probe_warning"] = str(exc)
    return info


def verify_output(mode: str, path: Path, extra_args: Sequence[str] = ()) -> Dict[str, Any]:
    cmd = [sys.executable, str(VERIFY_PY), mode, "--input", str(path), *extra_args]
    rc, out, err, dt = run_cmd(cmd)
    return {
        "passed": rc == 0,
        "returncode": rc,
        "elapsed_sec": dt,
        "stdout": out.strip(),
        "stderr": err.strip(),
    }


def _parse_apgluxe_rate(text: str) -> Optional[float]:
    m = re.findall(r"([0-9]+(?:\.[0-9]+)?)\s+soups/second\s+overall", text)
    if m:
        return float(m[-1])
    return None


def _parse_drift_stats(text: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    m_found = re.search(
        r"Found\s+(\d+)\s+oscillators(?:\s+\((\d+)\s+with unknown rotors\))?,\s*"
        r"(\d+)\s+stable,\s*(\d+)\s+fizzles,\s*(\d+)\s+max gen"
        r"(?:,\s*(\d+)\s+escapes?)?(?:;\s*printed\s+(\d+))?",
        text,
    )
    if m_found:
        osc = int(m_found.group(1))
        unk = int(m_found.group(2)) if m_found.group(2) is not None else 0
        stb = int(m_found.group(3))
        fiz = int(m_found.group(4))
        mxg = int(m_found.group(5))
        esc = int(m_found.group(6)) if m_found.group(6) is not None else 0
        prt = int(m_found.group(7)) if m_found.group(7) is not None else None
        out.update({
            "oscillators_found": osc,
            "unknown_rotors": unk,
            "stable_found": stb,
            "fizzles_found": fiz,
            "max_gen_found": mxg,
            "escapes_found": esc,
            "total_found": osc + stb + fiz + mxg + esc,
        })
        if prt is not None:
            out["printed_results"] = prt
    m_cap = re.search(r"(\d+)\s+more results weren't printed", text)
    if m_cap:
        out["capped_results"] = int(m_cap.group(1))
    m_steps = re.search(r"(\d+)\s+steps", text)
    if m_steps:
        out["steps"] = int(m_steps.group(1))
    return out


def _parse_golx_react_stats(stdout_text: str, jsonl_path: Path) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    m = re.search(r"outcomes=(\d+)\s+nodes=(\d+)", stdout_text)
    if m:
        out["outcomes_found"] = int(m.group(1))
        out["nodes"] = int(m.group(2))
    if jsonl_path.exists():
        lines = [ln for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        out["jsonl_lines"] = len(lines)
        out.setdefault("outcomes_found", len(lines))
    return out


def _parse_velocity_ikpx2(vel: str) -> Tuple[int, int, int]:
    """ikpx2 emits ships travelling (-hd, -vd) per period (lifelib pat[p](hd, vd) == pat)."""
    v = vel.strip()
    m = re.fullmatch(r"\((\d+),(\d+)\)c/(\d+)", v)
    if m:
        return -int(m.group(1)), -int(m.group(2)), int(m.group(3))
    m = re.fullmatch(r"(\d*)c/(\d+)([do]?)", v)
    if m:
        num = int(m.group(1)) if m.group(1) else 1
        den = int(m.group(2))
        kind = m.group(3)
        if kind == "d":
            return -num, -num, den
        return 0, -num, den
    raise ValueError(f"Unsupported velocity format: {vel}")


def _extract_ikpx2_ships(stdout_text: str, vel: str, rule: str = "B3/S23") -> List[Dict[str, Any]]:
    dx, dy, period = _parse_velocity_ikpx2(vel)
    ansi_re = re.compile(r"\x1b\[[0-9;]*m")
    lines = [ansi_re.sub("", ln).rstrip("\r\n") for ln in stdout_text.splitlines()]
    ships: List[Dict[str, Any]] = []
    i = 0
    while i < len(lines):
        m = re.search(r"#C completed spaceship:\s*(\S+)", lines[i])
        if m:
            apgcode = m.group(1)
            j = i + 1
            while j < len(lines) and not lines[j].startswith("x = "):
                j += 1
            if j < len(lines):
                rle_lines = [lines[j]]
                j += 1
                while j < len(lines):
                    s = lines[j].strip()
                    if not s or s.startswith("#"):
                        j += 1
                        continue
                    rle_lines.append(s)
                    if "!" in s:
                        break
                    j += 1
                ships.append({
                    "rule": rule,
                    "apgcode": apgcode,
                    "dx": dx,
                    "dy": dy,
                    "period": period,
                    "rle": "\n".join(rle_lines) + "\n",
                })
                i = j
        i += 1
    return ships


# ---------------------------------------------------------------------------
# Benchmark Implementations (B1 - B7)
# ---------------------------------------------------------------------------

def bench_soup(
    bid: str,
    rule: str,
    soups: int,
    threads_list: List[int],
    golx_bin: Path,
    apgluxe_bin: Path,
    artifacts_dir: Path,
) -> Dict[str, Any]:
    runs: List[Dict[str, Any]] = []
    for t in threads_list:
        seed = f"bench_{bid}_t{t}_"
        golx_json = artifacts_dir / f"{bid}_golx_t{t}.json"
        rc_g, out_g, err_g, dt_g = run_cmd([
            str(golx_bin), "soup",
            "--rule", rule,
            "--sym", "C1",
            "--soups", str(soups),
            "--seed", seed,
            "--threads", str(t),
            "--json", str(golx_json),
        ], timeout=1800)
        ver = verify_output("soup", golx_json, ["--max-samples", "50"]) if (rc_g == 0 and golx_json.exists()) else {"passed": False, "stderr": err_g}

        golx_rate = soups / dt_g if dt_g > 0 else 0.0
        if golx_json.exists():
            try:
                jd = json.loads(golx_json.read_text(encoding="utf-8"))
                if jd.get("soups_per_sec"):
                    golx_rate = float(jd["soups_per_sec"])
            except Exception:
                pass

        # Baseline apgluxe in isolated temp dir (avoids log.* clutter)
        with tempfile.TemporaryDirectory() as tmpd:
            rc_a, out_a, err_a, dt_a = run_cmd([
                str(apgluxe_bin),
                "-n", str(soups),
                "-s", seed,
                "-p", str(t),
                "-t", "1",
                "-i", "1",
                "-L", "1",
                "-v", "0",
            ], cwd=Path(tmpd), timeout=1800)
        apg_rate = _parse_apgluxe_rate(out_a + "\n" + err_a) or (soups / dt_a if dt_a > 0 else 0.0)

        runs.append({
            "threads": t,
            "soups": soups,
            "golx": {
                "returncode": rc_g,
                "wall_sec": round(dt_g, 4),
                "soups_per_sec": round(golx_rate, 2),
                "verified": ver["passed"],
                "verify_summary": ver.get("stdout", ""),
            },
            "apgluxe": {
                "returncode": rc_a,
                "wall_sec": round(dt_a, 4),
                "soups_per_sec": round(apg_rate, 2),
            },
            "speedup_wall": round(dt_a / dt_g, 3) if dt_g > 0 else None,
            "speedup_rate": round(golx_rate / apg_rate, 3) if apg_rate > 0 else None,
        })
    return {"id": bid, "category": "soup", "rule": rule, "runs": runs}


def bench_b3_ship_c3(
    threads_list: List[int],
    golx_bin: Path,
    ikpx2_bin: Path,
    artifacts_dir: Path,
    quick: bool,
) -> Dict[str, Any]:
    runs: List[Dict[str, Any]] = []
    # B3a: Apples-to-apples c/3 search space parity at T=1 and T=T_max.
    # Note: ikpx2 searches c1 + gutter + even/odd symmetric subproblems up to half-width x=10
    # (starting from width 2, ignoring -w 8) and finds odd-symmetric xq3_mhqkzarahh0heezdhb5
    # (half-width 8, full width 15). We run golx with matching --sym odd -w 8 -x 10 and
    # verify emitted ships from BOTH golx and ikpx2 with verify_results.py.
    for t in threads_list:
        golx_json = artifacts_dir / f"B3a_golx_odd_t{t}.json"
        rc_g, out_g, err_g, dt_g = run_cmd([
            str(golx_bin), "ship",
            "--rule", "B3/S23",
            "-v", "c/3",
            "--sym", "odd",
            "-w", "8", "-x", "10",
            "--max-solutions", "1",
            "--threads", str(t),
            "--max-time", "120",
            "--json", str(golx_json),
        ], timeout=150)
        if rc_g == 0 and golx_json.exists():
            raw_b3a = golx_json.read_text().strip()
            try:
                is_empty_b3a = (not raw_b3a) or (json.loads(raw_b3a) == [])
            except Exception:
                is_empty_b3a = False
            ver = {"passed": False, "stderr": "0 ships found in B3a"} if is_empty_b3a else verify_output("ship", golx_json)
        else:
            ver = {"passed": False, "stderr": err_g}

        with tempfile.TemporaryDirectory() as tmpd:
            ik_res = run_streaming_until_k_matches(
                [str(ikpx2_bin), "-v", "c/3", "-w", "8", "-x", "10", "-p", str(t)],
                pattern=re.compile(r"#C completed spaceship:"),
                target_matches=1,
                cwd=Path(tmpd),
                timeout=30.0 if quick else 120.0,
            )
        ik_ships = _extract_ikpx2_ships(ik_res.get("all_output", ""), "c/3", "B3/S23")
        ik_ver: Dict[str, Any] = {"passed": False}
        if ik_ships:
            ik_json = artifacts_dir / f"B3a_ikpx2_t{t}.json"
            ik_json.write_text(json.dumps(ik_ships, indent=2), encoding="utf-8")
            ik_ver = verify_output("ship", ik_json)
        ik_time = ik_res["first_match_sec"] or ik_res["elapsed_sec"]
        runs.append({
            "subcase": "B3a_first_c3_odd_w8_10",
            "threads": t,
            "golx": {"returncode": rc_g, "wall_sec": round(dt_g, 4), "verified": ver["passed"], "verify_summary": ver.get("stdout", "")},
            "ikpx2": {
                "first_ship_sec": round(ik_time, 4),
                "found": ik_res["first_match_sec"] is not None,
                "timed_out": ik_res["timed_out"],
                "verified": ik_ver["passed"],
            },
            "speedup": round(ik_time / dt_g, 3) if dt_g > 0 else None,
        })

    # B3b: c/3 c1 width exhaustion (W=7..9 full/default, W=5..6 quick) at T_max
    t_max = threads_list[-1]
    w_lo, w_hi = (5, 6) if quick else (7, 9)
    lim_s = 15 if quick else 120
    golx_json = artifacts_dir / f"B3b_golx_t{t_max}.json"
    rc_g, out_g, err_g, dt_g = run_cmd([
        str(golx_bin), "ship",
        "--rule", "B3/S23",
        "-v", "c/3",
        "--sym", "c1",
        "-w", str(w_lo), "-x", str(w_hi),
        "--max-solutions", "0",
        "--threads", str(t_max),
        "--max-time", str(lim_s),
        "--json", str(golx_json),
    ], timeout=lim_s + 30)
    if rc_g == 0 and golx_json.exists():
        raw_b3b = golx_json.read_text().strip()
        try:
            is_empty_b3b = (not raw_b3b) or (json.loads(raw_b3b) == [])
        except Exception:
            is_empty_b3b = False
        if is_empty_b3b:
            ver = {"passed": True, "stdout": "0 ships (exhausted cleanly)"}
        else:
            ver = verify_output("ship", golx_json)
    else:
        ver = {"passed": False, "stderr": err_g}
    with tempfile.TemporaryDirectory() as tmpd:
        rc_i, out_i, err_i, dt_i = run_cmd(
            ["timeout", f"{lim_s}s", str(ikpx2_bin), "-v", "c/3", "-w", str(w_lo), "-x", str(w_hi), "-p", str(t_max)],
            cwd=Path(tmpd),
            timeout=lim_s + 20,
        )
    runs.append({
        "subcase": f"B3b_exhaust_c3_c1_w{w_lo}_{w_hi}",
        "threads": t_max,
        "golx": {"returncode": rc_g, "wall_sec": round(dt_g, 4), "verified": ver["passed"], "verify_summary": ver.get("stdout", "")},
        "ikpx2": {"returncode": rc_i, "wall_sec": round(dt_i, 4)},
        "speedup": round(dt_i / dt_g, 3) if dt_g > 0 else None,
        "note": "golx restricts to c1 (0 ships); ikpx2 has no c1-only flag and also widens symmetric subproblems",
    })

    # B3c: golx dedicated --sym even feature benchmark (W=8..10, Turtle)
    golx_even_json = artifacts_dir / f"B3c_golx_even_t{t_max}.json"
    rc_e, _, _, dt_e = run_cmd([
        str(golx_bin), "ship",
        "--rule", "B3/S23",
        "-v", "c/3",
        "--sym", "even",
        "-w", "8", "-x", "10",
        "--max-solutions", "1",
        "--threads", str(t_max),
        "--max-time", "60",
        "--json", str(golx_even_json),
    ], timeout=90)
    ver_e = verify_output("ship", golx_even_json) if (rc_e == 0 and golx_even_json.exists() and golx_even_json.read_text().strip() not in ("", "[]")) else {"passed": False}
    runs.append({
        "subcase": "B3c_golx_sym_even_w8_10",
        "threads": t_max,
        "golx": {"returncode": rc_e, "wall_sec": round(dt_e, 4), "verified": ver_e["passed"]},
    })
    return {"id": "B3", "category": "ship", "rule": "B3/S23", "runs": runs}


def bench_ship_k_solutions(
    bid: str,
    rule: str,
    vel: str,
    w_lo: int,
    w_hi: int,
    k_sols: int,
    t_max: int,
    golx_bin: Path,
    ikpx2_bin: Path,
    artifacts_dir: Path,
    timeout_sec: int = 60,
) -> Dict[str, Any]:
    golx_json = artifacts_dir / f"{bid}_golx_t{t_max}.json"
    rc_g, out_g, err_g, dt_g = run_cmd([
        str(golx_bin), "ship",
        "--rule", rule,
        "-v", vel,
        "--sym", "c1",
        "-w", str(w_lo), "-x", str(w_hi),
        "--max-solutions", str(k_sols),
        "--threads", str(t_max),
        "--max-time", str(timeout_sec),
        "--json", str(golx_json),
    ], timeout=timeout_sec + 30)
    ver = verify_output("ship", golx_json) if (rc_g == 0 and golx_json.exists() and golx_json.read_text().strip() not in ("", "[]")) else {"passed": False}

    with tempfile.TemporaryDirectory() as tmpd:
        ik_res = run_streaming_until_k_matches(
            [str(ikpx2_bin), "-v", vel, "-w", str(w_lo), "-x", str(w_hi), "-p", str(t_max)],
            pattern=re.compile(r"#C completed spaceship:"),
            target_matches=k_sols,
            cwd=Path(tmpd),
            timeout=float(timeout_sec),
        )
    ik_ships = _extract_ikpx2_ships(ik_res.get("all_output", ""), vel, rule)
    ik_ver: Dict[str, Any] = {"passed": False}
    if ik_ships:
        ik_json = artifacts_dir / f"{bid}_ikpx2_t{t_max}.json"
        ik_json.write_text(json.dumps(ik_ships, indent=2), encoding="utf-8")
        ik_ver = verify_output("ship", ik_json)
    ik_time = ik_res["k_match_sec"] or ik_res["elapsed_sec"]
    return {
        "id": bid,
        "category": "ship",
        "rule": rule,
        "velocity": vel,
        "runs": [{
            "threads": t_max,
            "width_range": f"{w_lo}..{w_hi}",
            "target_solutions": k_sols,
            "golx": {"returncode": rc_g, "wall_sec": round(dt_g, 4), "verified": ver["passed"]},
            "ikpx2": {
                "wall_sec": round(ik_time, 4),
                "solutions_found": ik_res["matches_found"],
                "timed_out": ik_res["timed_out"],
                "verified": ik_ver["passed"],
            },
            "speedup": round(ik_time / dt_g, 3) if dt_g > 0 else None,
        }],
    }


def bench_b6_react_b3s23(
    threads_list: List[int],
    golx_bin: Path,
    dr_bin: Path,
    drift_bin: Path,
    artifacts_dir: Path,
    quick: bool,
) -> Dict[str, Any]:
    runs: List[Dict[str, Any]] = []
    dr_dir = dr_bin.parent  # contains knownrotors

    # 1. stillater c6 h4 w4 (T=1 vs dr & drift; T_max vs drift; plus --complete 1 verify)
    classic_stillater = "c6\nh4\nw4\nskipstable\nskipfizzle\nnopics\nr40 40\nooo\n.1.\nooo!\n\n"
    drift_stillater_cfg = (
        "rule = B3/S23\n"
        "max-changed = 6\n"
        "max-width = 4\n"
        "max-height = 4\n"
        "skip = stable, fizzle\n"
        "pattern:\n"
        "ooo\n"
        ".1.\n"
        "ooo!\n"
    )
    max_t = 8.0 if quick else 15.0

    for t in threads_list:
        in_file = artifacts_dir / "B6_stillater_classic.txt"
        in_file.write_text(classic_stillater, encoding="utf-8")
        golx_json = artifacts_dir / f"B6_stillater_c0_t{t}.jsonl"
        rc_g, out_g, err_g, dt_g = run_cmd([
            str(golx_bin), "react",
            "--rule", "B3/S23",
            "--mode", "drifter",
            "--classic",
            "--input", str(in_file),
            "--complete", "0",
            "--max-outcomes", "0",
            "--max-time", str(max_t),
            "--threads", str(t),
            "--json", str(golx_json),
        ], timeout=int(max_t) + 30)

        # drift on native .cfg (avoids --classic / --no-finish flag conflicts; no --quiet so stats parse cleanly)
        with tempfile.TemporaryDirectory() as tmpd:
            cfg_path = Path(tmpd) / "B6_stillater.cfg"
            cfg_path.write_text(drift_stillater_cfg, encoding="utf-8")
            rc_df, out_df, err_df, dt_df = run_cmd([
                str(drift_bin), str(cfg_path),
                "--no-pics", "--no-rle", "--no-finish", "--no-save",
                "--max-results", "0",
                "--threads", str(t),
                "--max-time", str(int(max_t)),
            ], cwd=Path(tmpd), timeout=int(max_t) + 15)

        entry: Dict[str, Any] = {
            "workload": "stillater_c6_h4_w4",
            "threads": t,
            "golx_complete0": {
                "returncode": rc_g,
                "wall_sec": round(dt_g, 4),
                "stats": _parse_golx_react_stats(out_g, golx_json),
                "summary": out_g.strip().splitlines()[:3],
            },
            "drift": {"returncode": rc_df, "wall_sec": round(dt_df, 4), "stats": _parse_drift_stats(out_df + "\n" + err_df)},
            "speedup_vs_drift": round(dt_df / dt_g, 3) if dt_g > 0 else None,
        }

        if t == 1:
            rc_dr, out_dr, err_dr, dt_dr = run_cmd([
                "timeout", f"{int(max_t)}s",
                str(dr_bin),
            ], cwd=dr_dir, stdin_text=classic_stillater, timeout=int(max_t) + 15)
            dr_found = len(re.findall(r"^\*\*\*\*\*", out_dr, re.MULTILINE))
            entry["dr"] = {"returncode": rc_dr, "wall_sec": round(dt_dr, 4), "outcomes_found": dr_found}
            entry["speedup_vs_dr"] = round(dt_dr / dt_g, 3) if dt_g > 0 else None

        runs.append(entry)

    # Separate --complete 1 verification for B6
    comp_json = artifacts_dir / "B6_stillater_c1_verify.jsonl"
    rc_c, out_c, err_c, dt_c = run_cmd([
        str(golx_bin), "react",
        "--rule", "B3/S23",
        "--mode", "drifter",
        "--classic",
        "--input", str(artifacts_dir / "B6_stillater_classic.txt"),
        "--complete", "1",
        "--drop-incomplete",
        "--max-outcomes", "16",
        "--max-time", "15",
        "--threads", str(threads_list[-1]),
        "--json", str(comp_json),
    ], timeout=45)
    ver_b6 = verify_output("react", comp_json, ["--strict-complete"]) if (rc_c == 0 and comp_json.exists() and comp_json.read_text().strip()) else {"passed": False}

    # Standalone --mode catalyst verification (glider + eater1)
    cat_active = artifacts_dir / "B6_cat_glider.rle"
    cat_eater = artifacts_dir / "B6_cat_eater1.rle"
    cat_active.write_text("x = 3, y = 3, rule = B3/S23\nbo$2bo$3o!\n", encoding="utf-8")
    cat_eater.write_text("#N eater1\nx = 4, y = 4, rule = B3/S23\n2o$obo$2bo$2b2o!\n", encoding="utf-8")
    cat_json = artifacts_dir / "B6_catalyst_verify.jsonl"
    rc_cat, _, _, dt_cat = run_cmd([
        str(golx_bin), "react",
        "--rule", "B3/S23",
        "--mode", "catalyst",
        "--input", str(cat_active),
        "--catalysts", str(cat_eater),
        "--max-changed", "24",
        "--max-size", "24x24",
        "--max-gen", "40",
        "--max-restore-gen", "40",
        "--max-outcomes", "4",
        "--max-time", "15",
        "--threads", "1",
        "--json", str(cat_json),
    ], timeout=30)
    ver_cat = verify_output("react", cat_json, ["--catalyst", "--strict-complete"]) if (rc_cat == 0 and cat_json.exists() and cat_json.read_text().strip()) else {"passed": False}

    # 2. billiard-rot180 & sokwe-rot90 (T_max parity vs drift)
    t_max = threads_list[-1]
    billiard_pat = "444\n444\n444!\n"
    for name, sym_cmd, drift_sym, mc, sz in [
        ("billiard_rot180", "rot180symm", "rot180", 18, "9x9"),
        ("sokwe_rot90", "rot90symm", "rot90", 16, "8x8"),
    ]:
        cls_txt = f"c{mc}\nh{sz.split('x')[1]}\nw{sz.split('x')[0]}\n{sym_cmd}\nskipstable\nskipfizzle\nnopics\nr40 40\n{billiard_pat}\n"
        in_f = artifacts_dir / f"B6_{name}.txt"
        in_f.write_text(cls_txt, encoding="utf-8")
        g_out = artifacts_dir / f"B6_{name}_c0.jsonl"
        rc_g, out_g, err_g, dt_g = run_cmd([
            str(golx_bin), "react",
            "--rule", "B3/S23",
            "--mode", "drifter",
            "--classic",
            "--input", str(in_f),
            "--complete", "0",
            "--max-outcomes", "0",
            "--max-time", str(max_t),
            "--threads", str(t_max),
            "--json", str(g_out),
        ], timeout=int(max_t) + 30)

        p_f = artifacts_dir / f"B6_{name}_drift.rle"
        p_f.write_text(billiard_pat, encoding="utf-8")
        rc_df, out_df, err_df, dt_df = run_cmd([
            str(drift_bin),
            "--rule", "B3/S23",
            "--pattern", str(p_f),
            "--max-changed", str(mc),
            "--size", sz,
            "--symmetry", drift_sym,
            "--pattern-no-count",
            "--skip", "stable,fizzle",
            "--no-pics", "--no-rle", "--no-finish", "--no-save",
            "--max-results", "0",
            "--threads", str(t_max),
            "--max-time", str(int(max_t)),
        ], timeout=int(max_t) + 20)
        runs.append({
            "workload": name,
            "threads": t_max,
            "golx_complete0": {
                "returncode": rc_g,
                "wall_sec": round(dt_g, 4),
                "stats": _parse_golx_react_stats(out_g, g_out),
                "summary": out_g.strip().splitlines()[:3],
            },
            "drift": {"returncode": rc_df, "wall_sec": round(dt_df, 4), "stats": _parse_drift_stats(out_df + "\n" + err_df)},
        })

    return {
        "id": "B6",
        "category": "react",
        "rule": "B3/S23",
        "runs": runs,
        "complete1_verification": ver_b6,
        "catalyst_verification": {
            "returncode": rc_cat,
            "wall_sec": round(dt_cat, 4),
            **ver_cat,
        },
    }


def bench_b7_react_int(
    threads_list: List[int],
    golx_bin: Path,
    drift_bin: Path,
    artifacts_dir: Path,
    quick: bool,
) -> Dict[str, Any]:
    runs: List[Dict[str, Any]] = []
    max_t = 8.0 if quick else 15.0
    lh_in = artifacts_dir / "B7_a5_spark.rle"
    lh_in.write_text("x = 1, y = 1, rule = LifeHistory\nC!\n", encoding="utf-8")

    # Check if golx react supports --skip-stable / --skip-fizzle / --min-period / --skip-maxgen
    _, help_out, help_err, _ = run_cmd([str(golx_bin), "react", "--help"])
    help_txt = help_out + help_err
    has_filter_flags = "--skip-stable" in help_txt
    extra_filter = ["--skip-stable", "--skip-fizzle", "--min-period", "4"] if has_filter_flags else []
    if "--skip-maxgen" in help_txt:
        extra_filter.append("--skip-maxgen")

    for t in threads_list:
        g_out = artifacts_dir / f"B7_a5_c0_t{t}.jsonl"
        rc_g, out_g, err_g, dt_g = run_cmd([
            str(golx_bin), "react",
            "--rule", "B3/S23-a5",
            "--mode", "drifter",
            "--input", str(lh_in),
            "--max-changed", "6",
            "--max-size", "4x4",
            "--max-gen", "200",
            "--complete", "0",
            "--max-outcomes", "0",
            "--max-time", str(max_t),
            "--threads", str(t),
            *extra_filter,
            "--json", str(g_out),
        ], timeout=int(max_t) + 30)
        ver_c0 = verify_output("react", g_out) if (rc_g == 0 and g_out.exists() and g_out.read_text().strip()) else {"passed": False}

        rc_df, out_df, err_df, dt_df = run_cmd([
            str(drift_bin),
            "--rule", "B3/S23-a5",
            "--pattern", str(lh_in),
            "--max-changed", "6",
            "--size", "4x4",
            "--skip", "stable,fizzle",
            "--min-period", "4",
            "--no-pics", "--no-rle", "--no-finish", "--no-save",
            "--max-results", "0",
            "--threads", str(t),
            "--max-time", str(int(max_t)),
        ], timeout=int(max_t) + 20)

        runs.append({
            "workload": "a5_spark_oscillators",
            "threads": t,
            "filter_flags_parity": has_filter_flags,
            "golx_complete0": {
                "returncode": rc_g,
                "wall_sec": round(dt_g, 4),
                "stats": _parse_golx_react_stats(out_g, g_out),
                "verified": ver_c0["passed"],
                "verify_summary": ver_c0.get("stdout", "").splitlines()[-1] if ver_c0.get("stdout") else "",
                "summary": out_g.strip().splitlines()[:3],
            },
            "drift": {"returncode": rc_df, "wall_sec": round(dt_df, 4), "stats": _parse_drift_stats(out_df + "\n" + err_df)},
        })

    # K=20 time-to-first-20 outcomes at T=1 (golx --max-outcomes 20 vs drift --max-results 20)
    k20_json = artifacts_dir / "B7_a5_k20_t1.jsonl"
    rc_k20, out_k20, err_k20, dt_k20 = run_cmd([
        str(golx_bin), "react",
        "--rule", "B3/S23-a5",
        "--mode", "drifter",
        "--input", str(lh_in),
        "--max-changed", "6",
        "--max-size", "4x4",
        "--max-gen", "200",
        "--complete", "0",
        "--max-outcomes", "20",
        "--max-time", "15",
        "--threads", "1",
        *extra_filter,
        "--json", str(k20_json),
    ], timeout=30)
    ver_k20 = verify_output("react", k20_json) if (rc_k20 == 0 and k20_json.exists() and k20_json.read_text().strip()) else {"passed": False}

    drift_k20 = run_streaming_until_k_matches(
        [
            str(drift_bin),
            "--rule", "B3/S23-a5",
            "--pattern", str(lh_in),
            "--max-changed", "6",
            "--size", "4x4",
            "--skip", "stable,fizzle",
            "--min-period", "4",
            "--no-pics", "--no-rle", "--no-finish", "--no-save",
            "--max-results", "20",
            "--threads", "1",
            "--max-time", "15",
        ],
        pattern=re.compile(r"^\*\*\*\*\* #"),
        target_matches=20,
        timeout=20.0,
    )
    drift_k20_sec = drift_k20["k_match_sec"] or drift_k20["elapsed_sec"]
    runs.append({
        "workload": "a5_spark_k20_t1",
        "threads": 1,
        "target_outcomes": 20,
        "golx_complete0": {
            "returncode": rc_k20,
            "wall_sec": round(dt_k20, 4),
            "stats": _parse_golx_react_stats(out_k20, k20_json),
            "verified": ver_k20["passed"],
            "verify_summary": ver_k20.get("stdout", "").splitlines()[-1] if ver_k20.get("stdout") else "",
        },
        "drift": {
            "k20_sec": round(drift_k20_sec, 4),
            "matches_found": drift_k20["matches_found"],
            "timed_out": drift_k20["timed_out"],
        },
        "speedup_k20": round(drift_k20_sec / dt_k20, 3) if dt_k20 > 0 else None,
    })

    comp_json = artifacts_dir / "B7_a5_c1_verify.jsonl"
    rc_c, _, _, _ = run_cmd([
        str(golx_bin), "react",
        "--rule", "B3/S23-a5",
        "--mode", "drifter",
        "--input", str(lh_in),
        "--max-changed", "6",
        "--max-size", "4x4",
        "--max-gen", "200",
        "--complete", "1",
        "--drop-incomplete",
        "--max-outcomes", "16",
        "--max-time", "15",
        "--threads", str(threads_list[-1]),
        *extra_filter,
        "--json", str(comp_json),
    ], timeout=45)
    ver_b7 = verify_output("react", comp_json, ["--strict-complete"]) if (rc_c == 0 and comp_json.exists() and comp_json.read_text().strip()) else {"passed": False}

    return {
        "id": "B7",
        "category": "react",
        "rule": "B3/S23-a5",
        "note": "golx.outcomes_found is rhash-deduplicated unique outcomes whereas drift.oscillators_found counts raw pre-seenRotor oscillator leaves and drift.printed_results is its capped/unique-rotor stream",
        "runs": runs,
        "complete1_verification": ver_b7,
    }


def write_summary_md(report: Dict[str, Any], out_path: Path) -> None:
    lines = [
        "# Benchmark Report (`golx` vs Upstream Baselines)",
        "",
        f"- Timestamp (UTC): `{report['environment'].get('timestamp_utc', '')}`",
        f"- Platform: `{report['environment'].get('platform', '')}`",
        f"- Logical CPUs (`nproc`): `{report['environment'].get('nproc', '')}`",
        f"- Threads tested: `{report['threads_tested']}`",
        "",
        "## Results",
        "",
    ]
    for b in report["benchmarks"]:
        lines.append(f"### {b['id']} ({b['category']}, rule `{b['rule']}`)")
        lines.append("```json")
        lines.append(json.dumps(b, indent=2))
        lines.append("```")
        lines.append("")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_local(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir) if args.out_dir else (REPO_ROOT / "results" / "local")
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    artifacts_dir = out_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    golx_bin = REPO_ROOT / "build" / "golx"
    dr_bin = REPO_ROOT / "baselines" / "dr" / "dr"
    drift_bin = REPO_ROOT / "baselines" / "drift" / "drift" / "drift"
    apg_b3s23 = REPO_ROOT / "baselines" / "apgmera" / "apgluxe_b3s23"
    apg_int = REPO_ROOT / "baselines" / "apgmera" / "apgluxe_b3s2_i34q"
    ikpx_b3s23 = REPO_ROOT / "baselines" / "ikpx2" / "ikpx2_b3s23"
    ikpx_int = REPO_ROOT / "baselines" / "ikpx2" / "ikpx2_b3s2_i34q"

    for req in (golx_bin, dr_bin, drift_bin, apg_b3s23, apg_int, ikpx_b3s23, ikpx_int):
        if not req.exists():
            print(f"[run_benchmarks] Missing required binary: {req}", file=sys.stderr)
            return 2

    nproc = os.cpu_count() or 1
    t_max = args.threads_max if args.threads_max > 0 else min(8, nproc)
    threads_list = [1] if t_max == 1 else [1, t_max]

    selected = set(
        ["B1", "B2", "B3", "B4", "B5", "B6", "B7"]
        if args.benchmarks.lower() == "all"
        else [s.strip().upper() for s in args.benchmarks.split(",") if s.strip()]
    )

    b1_soups = 20000 if args.quick else (1000000 if args.full else args.b1_soups)
    b2_soups = 10000 if args.quick else (500000 if args.full else args.b2_soups)

    results: List[Dict[str, Any]] = []
    if "B1" in selected:
        print("[run_benchmarks] Running B1...", flush=True)
        results.append(bench_soup("B1", "B3/S23", b1_soups, threads_list, golx_bin, apg_b3s23, artifacts_dir))
    if "B2" in selected:
        print("[run_benchmarks] Running B2...", flush=True)
        results.append(bench_soup("B2", "B3/S2-i34q", b2_soups, threads_list, golx_bin, apg_int, artifacts_dir))
    if "B3" in selected:
        print("[run_benchmarks] Running B3...", flush=True)
        results.append(bench_b3_ship_c3(threads_list, golx_bin, ikpx_b3s23, artifacts_dir, args.quick))
    if "B4" in selected:
        print("[run_benchmarks] Running B4...", flush=True)
        k_b4 = 10 if args.quick else 25
        w_hi = 5 if args.quick else 7
        results.append(bench_ship_k_solutions("B4", "B3/S23", "c/4d", 3, w_hi, k_b4, t_max, golx_bin, ikpx_b3s23, artifacts_dir, 20 if args.quick else 60))
    if "B5" in selected:
        print("[run_benchmarks] Running B5...", flush=True)
        k_b5 = 5 if args.quick else 20
        w_hi = 5 if args.quick else 6
        results.append(bench_ship_k_solutions("B5", "B3/S2-i34q", "c/5", 3, w_hi, k_b5, t_max, golx_bin, ikpx_int, artifacts_dir, 20 if args.quick else 60))
    if "B6" in selected:
        print("[run_benchmarks] Running B6...", flush=True)
        results.append(bench_b6_react_b3s23(threads_list, golx_bin, dr_bin, drift_bin, artifacts_dir, args.quick))
    if "B7" in selected:
        print("[run_benchmarks] Running B7...", flush=True)
        results.append(bench_b7_react_int(threads_list, golx_bin, drift_bin, artifacts_dir, args.quick))

    report = {
        "environment": collect_env_info(golx_bin),
        "threads_tested": threads_list,
        "quick_mode": args.quick,
        "benchmarks": results,
    }
    json_out = out_dir / "benchmark_results.json"
    json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_summary_md(report, out_dir / "benchmark_summary.md")
    print(f"[run_benchmarks] Wrote {json_out}")
    return 0


def _create_clean_source_tarball(tar_path: Path) -> None:
    exclude_top = {".git", "build", "baselines", "results"}
    with tarfile.open(tar_path, "w:gz") as tf:
        for item in REPO_ROOT.iterdir():
            if item.name in exclude_top:
                continue
            def _filter(ti: tarfile.TarInfo) -> Optional[tarfile.TarInfo]:
                if "__pycache__" in ti.name or ti.name.endswith(".pyc"):
                    return None
                return ti
            tf.add(item, arcname=item.name, filter=_filter)


def run_colab(args: argparse.Namespace) -> int:
    colab_bin = args.colab_bin
    if not Path(colab_bin).exists() and shutil.which(colab_bin) is None:
        print(f"[run_benchmarks] colab CLI not found at {colab_bin}", file=sys.stderr)
        return 2

    session = args.colab_session
    out_dir = Path(args.out_dir) if args.out_dir else (REPO_ROOT / "results" / "colab")
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmpd:
        tmp_path = Path(tmpd)
        src_tar = tmp_path / "golx_src.tar.gz"
        _create_clean_source_tarball(src_tar)

        new_cmd = [colab_bin, "new", "-s", session]
        if args.colab_gpu:
            new_cmd.extend(["--gpu", args.colab_gpu])
        if args.colab_high_mem:
            new_cmd.append("--high-mem")
        print(f"[colab] Creating session '{session}'...")
        rc, out, err, _ = run_cmd(new_cmd, timeout=300)
        if rc != 0:
            print(f"[colab] Failed creating session:\n{out}\n{err}", file=sys.stderr)
            return 1

        try:
            print("[colab] Uploading clean source tarball...", flush=True)
            for attempt in range(1, 5):
                rc, out, err, _ = run_cmd([colab_bin, "upload", "-s", session, str(src_tar), "/content/golx_src.tar.gz"], timeout=300)
                if rc == 0:
                    break
                if attempt == 4:
                    raise RuntimeError(f"colab upload failed:\n{out}\n{err}")
                print(f"[colab] Upload attempt {attempt} failed (retrying in 5s): {err.strip()}", flush=True)
                time.sleep(5)

            extra_flags = []
            if args.quick:
                extra_flags.append("--quick")
            if args.full:
                extra_flags.append("--full")
            if args.benchmarks != "all":
                extra_flags.extend(["--benchmarks", args.benchmarks])
            if args.b1_soups != 200000:
                extra_flags.extend(["--b1-soups", str(args.b1_soups)])
            if args.b2_soups != 100000:
                extra_flags.extend(["--b2-soups", str(args.b2_soups)])
            if args.threads_max > 0:
                extra_flags.extend(["--threads-max", str(args.threads_max)])

            remote_py = tmp_path / "colab_driver.py"
            remote_py.write_text(f"""import subprocess, sys, tarfile, shutil, traceback
from pathlib import Path

work = Path('/content/gol_search')
done_path = Path('/content/colab_gate1.done')
rc_final = 1

try:
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    with tarfile.open('/content/golx_src.tar.gz', 'r:gz') as tf:
        tf.extractall(work)

    def sh(cmd):
        print('>>>', cmd, flush=True)
        r = subprocess.run(cmd, cwd=str(work), shell=True)
        if r.returncode != 0:
            raise SystemExit(r.returncode)

    sh('sudo apt-get update -qq && sudo apt-get install -y -qq ninja-build cmake g++ gcc make python3 >/dev/null 2>&1 || true')
    sh('bash scripts/build.sh')
    sh('bash scripts/setup_baselines.sh')
    sh('ctest --test-dir build --output-on-failure')
    sh('python3 tests/verify_results.py --self-test')
    sh('python3 -u scripts/run_benchmarks.py --mode local --out-dir /content/gol_search/results/colab {" ".join(extra_flags)}')

    with tarfile.open('/content/colab_results.tar.gz', 'w:gz') as tf:
        tf.add('/content/gol_search/results/colab', arcname='.')
    rc_final = 0
    print('[colab_driver] DONE', flush=True)
except SystemExit as e:
    rc_final = int(e.code) if isinstance(e.code, int) else 1
    print(f'[colab_driver] FAILED exit={{rc_final}}', flush=True)
except Exception:
    traceback.print_exc()
    rc_final = 1
finally:
    done_path.write_text(str(rc_final), encoding='utf-8')
""", encoding="utf-8")

            rc, out, err, _ = run_cmd([colab_bin, "upload", "-s", session, str(remote_py), "/content/colab_driver.py"], timeout=120)
            if rc != 0:
                raise RuntimeError(f"colab upload driver failed:\n{out}\n{err}")

            launch_py = tmp_path / "colab_launch.py"
            launch_py.write_text("""import subprocess, os
for p in ('/content/colab_gate1.done', '/content/colab_gate1.log', '/content/colab_results.tar.gz'):
    if os.path.exists(p):
        os.remove(p)
log_f = open('/content/colab_gate1.log', 'w', buffering=1)
proc = subprocess.Popen(
    ['python3', '-u', '/content/colab_driver.py'],
    stdin=subprocess.DEVNULL,
    stdout=log_f,
    stderr=subprocess.STDOUT,
    start_new_session=True,
)
print(f'DETACHED_PID={proc.pid}', flush=True)
""", encoding="utf-8")

            print("[colab] Launching detached build + baselines + CTest + verify + benchmarks on Colab VM...", flush=True)
            rc, out, err, _ = run_cmd([colab_bin, "exec", "-s", session, "--timeout", "60", "-f", str(launch_py)], timeout=120)
            print(out.strip(), flush=True)
            if rc != 0:
                raise RuntimeError(f"colab launch failed (exit {rc}):\n{out}\n{err}")

            t_wait0 = time.monotonic()
            max_wait_sec = 3600.0
            while True:
                time.sleep(30)
                rc_ls, out_ls, _, _ = run_cmd([colab_bin, "ls", "-s", session, "/content"], timeout=60)
                elapsed_min = (time.monotonic() - t_wait0) / 60.0
                if rc_ls == 0 and "colab_gate1.done" in out_ls.splitlines():
                    print(f"[colab] Detected colab_gate1.done after {elapsed_min:.1f}m.", flush=True)
                    break
                print(f"[colab] Still running ({elapsed_min:.1f}m elapsed)...", flush=True)
                if (time.monotonic() - t_wait0) > max_wait_sec:
                    raise TimeoutError(f"Colab benchmark exceeded {max_wait_sec}s")

            local_done = tmp_path / "colab_gate1.done"
            local_log = out_dir / "remote_gate1.log"
            run_cmd([colab_bin, "download", "-s", session, "/content/colab_gate1.done", str(local_done)], timeout=120)
            run_cmd([colab_bin, "download", "-s", session, "/content/colab_gate1.log", str(local_log)], timeout=180)
            done_rc = int(local_done.read_text(encoding="utf-8").strip()) if local_done.exists() else 1
            if local_log.exists():
                log_txt = local_log.read_text(encoding="utf-8", errors="replace")
                print("\n".join(log_txt.splitlines()[-40:]), flush=True)
            if done_rc != 0:
                raise RuntimeError(f"Remote colab_driver failed with exit code {done_rc} (see {local_log})")

            local_res_tar = tmp_path / "colab_results.tar.gz"
            print("[colab] Downloading results tarball...", flush=True)
            rc, out, err, _ = run_cmd([colab_bin, "download", "-s", session, "/content/colab_results.tar.gz", str(local_res_tar)], timeout=300)
            if rc != 0:
                raise RuntimeError(f"colab download failed:\n{out}\n{err}")

            with tarfile.open(local_res_tar, "r:gz") as tf:
                tf.extractall(out_dir)
            print(f"[colab] Extracted Colab benchmark results into {out_dir}", flush=True)
        finally:
            print(f"[colab] Stopping session '{session}'...", flush=True)
            run_cmd([colab_bin, "stop", "-s", session], timeout=120)

    return 0


def resolve_golx_bin(golx_bin_arg: str) -> Optional[Path]:
    if golx_bin_arg:
        p = Path(golx_bin_arg)
        if not p.is_absolute():
            p = REPO_ROOT / p
        return p if p.exists() else None
    candidates = [
        REPO_ROOT / "build_win" / "golx.exe",
        REPO_ROOT / "build_win" / "Release" / "golx.exe",
        REPO_ROOT / "build" / "golx",
        REPO_ROOT / "build" / "golx.exe",
    ]
    for c in candidates:
        if c.exists():
            return c
    which_bin = shutil.which("golx")
    return Path(which_bin) if which_bin else None


def _run_soup_gpu_case(
    case_id: str,
    rule: str,
    soups: int,
    max_gen: int,
    seed: str,
    t_max: int,
    trials: int,
    baseline_trials: int,
    golx_bin: Path,
    artifacts_dir: Path,
) -> Dict[str, Any]:
    modes = [
        ("cpu", ["--backend", "cpu"], trials),
        ("gpu_baseline", ["--gpu-baseline"], baseline_trials),
        ("gpu", ["--gpu"], trials),
    ]
    results_by_mode: Dict[str, Dict[str, Any]] = {}

    for mode_key, backend_flags, n_trials in modes:
        trial_records: List[Dict[str, Any]] = []
        last_json: Optional[Path] = None
        last_data: Optional[Dict[str, Any]] = None
        for tr in range(max(1, n_trials)):
            json_path = artifacts_dir / f"{case_id}_{mode_key}_t{tr}.json"
            cmd = [
                str(golx_bin), "soup",
                "--rule", rule,
                "--sym", "C1",
                "--soups", str(soups),
                "--max-gen", str(max_gen),
                "--seed", seed,
                "--threads", str(t_max),
                *backend_flags,
                "--json", str(json_path),
            ]
            rc, out, err, dt = run_cmd(cmd, timeout=1800)
            if rc != 0 or not json_path.exists():
                raise RuntimeError(f"soup {case_id} {mode_key} failed (rc={rc}): {err}\n{out}")
            jd = json.loads(json_path.read_text(encoding="utf-8"))
            elapsed = float(jd.get("elapsed_sec") or dt)
            rate = float(jd.get("soups_per_sec") or (soups / elapsed if elapsed > 0 else 0.0))
            m_be = re.search(r"backend=([^\s]+)", out)
            trial_records.append({
                "trial": tr,
                "elapsed_sec": round(elapsed, 4),
                "wall_sec": round(dt, 4),
                "soups_per_sec": round(rate, 2),
                "reported_backend": m_be.group(1) if m_be else mode_key,
                "stage_a_stabilized": int(jd.get("stage_a_stabilized", 0)),
                "stage_b_promoted": int(jd.get("stage_b_promoted", 0)),
                "total_objects": int(jd.get("total_objects", 0)),
                "unique_apgcodes": len(jd.get("census", {})),
            })
            last_json = json_path
            last_data = jd

        assert last_json is not None and last_data is not None
        max_samp = "2" if rule == "B2e3-jnqr8/S234cijrty" else "50"
        ver = verify_output("soup", last_json, ["--max-samples", max_samp])
        if not ver["passed"] and mode_key != "gpu_baseline":
            raise RuntimeError(f"verify_results failed for {case_id} {mode_key}: {ver}")

        med_elapsed = float(statistics.median(r["elapsed_sec"] for r in trial_records))
        med_rate = float(statistics.median(r["soups_per_sec"] for r in trial_records))
        results_by_mode[mode_key] = {
            "reported_backend": trial_records[0]["reported_backend"],
            "trials": trial_records,
            "median_elapsed_sec": round(med_elapsed, 4),
            "median_soups_per_sec": round(med_rate, 2),
            "stage_a_stabilized": int(last_data.get("stage_a_stabilized", 0)),
            "stage_b_promoted": int(last_data.get("stage_b_promoted", 0)),
            "total_objects": int(last_data.get("total_objects", 0)),
            "unique_apgcodes": len(last_data.get("census", {})),
            "verified": ver["passed"],
            "verify_summary": ver.get("stdout", "").splitlines()[-1] if ver.get("stdout") else "",
            "verify_error": ver.get("stderr", "").splitlines()[-1] if (not ver["passed"] and ver.get("stderr")) else "",
        }

    cpu_rate = results_by_mode["cpu"]["median_soups_per_sec"]
    base_rate = results_by_mode["gpu_baseline"]["median_soups_per_sec"]
    gpu_rate = results_by_mode["gpu"]["median_soups_per_sec"]

    stage_parity = (
        results_by_mode["cpu"]["stage_a_stabilized"] == results_by_mode["gpu"]["stage_a_stabilized"]
        and results_by_mode["cpu"]["stage_b_promoted"] == results_by_mode["gpu"]["stage_b_promoted"]
        and results_by_mode["cpu"]["stage_a_stabilized"] == results_by_mode["gpu_baseline"]["stage_a_stabilized"]
    )

    return {
        "id": case_id,
        "category": "soup",
        "rule": rule,
        "sym": "C1",
        "soups": soups,
        "max_gen": max_gen,
        "seed": seed,
        "threads": t_max,
        "stage_parity_exact": stage_parity,
        "cpu": results_by_mode["cpu"],
        "gpu_baseline": results_by_mode["gpu_baseline"],
        "gpu": results_by_mode["gpu"],
        "speedup_vs_cpu": round(gpu_rate / cpu_rate, 3) if cpu_rate > 0 else None,
        "speedup_vs_baseline_cuda": round(gpu_rate / base_rate, 3) if base_rate > 0 else None,
    }


def _run_gun_gpu_case(
    case_id: str,
    rule: str,
    gun_mode: str,
    sym: str,
    soups: int,
    seed: str,
    screen_gen: int,
    max_gen: int,
    t_max: int,
    trials: int,
    golx_bin: Path,
    artifacts_dir: Path,
    input_rle_path: Optional[Path] = None,
) -> Dict[str, Any]:
    results_by_mode: Dict[str, Dict[str, Any]] = {}
    parsed_lists: Dict[str, List[Dict[str, Any]]] = {}

    for mode_key, backend_flag in [("cpu", "cpu"), ("gpu", "gpu")]:
        trial_records: List[Dict[str, Any]] = []
        last_json: Optional[Path] = None
        last_recs: List[Dict[str, Any]] = []
        for tr in range(max(1, trials)):
            json_path = artifacts_dir / f"{case_id}_{mode_key}_t{tr}.json"
            cmd = [
                str(golx_bin), "gun",
                "--rule", rule,
                "--mode", gun_mode,
                "--sym", sym,
                "--screen-gen", str(screen_gen),
                "--max-gen", str(max_gen),
                "--max-solutions", "0",
                "--threads", str(t_max),
                "--backend", backend_flag,
                "--json", str(json_path),
            ]
            if gun_mode == "soup":
                cmd.extend(["-n", str(soups), "-s", seed])
            else:
                assert input_rle_path is not None
                cmd.extend(["--input", str(input_rle_path)])

            rc, out, err, dt = run_cmd(cmd, timeout=1800)
            if rc != 0 or not json_path.exists():
                raise RuntimeError(f"gun {case_id} {mode_key} failed (rc={rc}): {err}\n{out}")

            recs = json.loads(json_path.read_text(encoding="utf-8"))
            m_stats = re.search(
                r"backend=([^\s]+)\s+threads=\d+\s+tested=(\d+)\s+screened=(\d+)\s+elapsed=([0-9.]+)s\s+rate=([0-9.]+)",
                out,
            )
            tested = int(m_stats.group(2)) if m_stats else soups
            screened = int(m_stats.group(3)) if m_stats else 0
            elapsed = float(m_stats.group(4)) if m_stats else dt
            rate = float(m_stats.group(5)) if m_stats else (tested / elapsed if elapsed > 0 else 0.0)
            reported_be = m_stats.group(1) if m_stats else mode_key

            trial_records.append({
                "trial": tr,
                "reported_backend": reported_be,
                "tested": tested,
                "screened": screened,
                "elapsed_sec": round(elapsed, 4),
                "wall_sec": round(dt, 4),
                "cands_per_sec": round(rate, 2),
                "guns_found": len(recs),
            })
            last_json = json_path
            last_recs = recs

        assert last_json is not None
        if last_recs:
            ver = verify_output("gun", last_json)
            if not ver["passed"]:
                raise RuntimeError(f"verify_results --mode gun failed for {case_id} {mode_key}: {ver}")
        else:
            ver = {"passed": True, "stdout": "0 guns found (exhausted cleanly)"}

        med_elapsed = float(statistics.median(r["elapsed_sec"] for r in trial_records))
        med_rate = float(statistics.median(r["cands_per_sec"] for r in trial_records))
        parsed_lists[mode_key] = last_recs
        results_by_mode[mode_key] = {
            "reported_backend": trial_records[0]["reported_backend"],
            "trials": trial_records,
            "tested": trial_records[0]["tested"],
            "screened": trial_records[0]["screened"],
            "guns_found": len(last_recs),
            "apgcodes": [r.get("apgcode", "") for r in last_recs],
            "median_elapsed_sec": round(med_elapsed, 4),
            "median_cands_per_sec": round(med_rate, 2),
            "verified": ver["passed"],
            "verify_summary": ver.get("stdout", "").splitlines()[-1] if ver.get("stdout") else "",
            "verify_error": ver.get("stderr", "").splitlines()[-1] if (not ver["passed"] and ver.get("stderr")) else "",
        }

    cpu_codes = [(r.get("source_index"), r.get("apgcode"), r.get("gun_period")) for r in parsed_lists["cpu"]]
    gpu_codes = [(r.get("source_index"), r.get("apgcode"), r.get("gun_period")) for r in parsed_lists["gpu"]]
    parity_exact = (
        cpu_codes == gpu_codes
        and results_by_mode["cpu"]["tested"] == results_by_mode["gpu"]["tested"]
    )
    if not parity_exact:
        raise RuntimeError(f"Gun CPU vs GPU parity mismatch on {case_id}!")

    cpu_rate = results_by_mode["cpu"]["median_cands_per_sec"]
    gpu_rate = results_by_mode["gpu"]["median_cands_per_sec"]

    return {
        "id": case_id,
        "category": "gun",
        "gun_mode": gun_mode,
        "rule": rule,
        "sym": sym,
        "candidates_tested": results_by_mode["cpu"]["tested"],
        "screen_gen": screen_gen,
        "max_gen": max_gen,
        "threads": t_max,
        "parity_exact": parity_exact,
        "cpu": results_by_mode["cpu"],
        "gpu": results_by_mode["gpu"],
        "gpu_vs_cpu": round(gpu_rate / cpu_rate, 3) if cpu_rate > 0 else None,
    }


def write_gpu_summary_md(report: Dict[str, Any], out_path: Path) -> None:
    env = report["environment"]
    gpu_det = env.get("gpu_details", {})
    lines = [
        "# GPU & Glider Gun Benchmark Report (`golx`)",
        "",
        f"- Timestamp (UTC): `{env.get('timestamp_utc', '')}`",
        f"- Platform: `{env.get('platform', '')}`",
        f"- CPU: `{env.get('cpu_model', env.get('machine', ''))}` (`nproc={env.get('nproc', '')}`, `threads_max={env.get('threads_max', '')}`)",
        f"- GPU: `{env.get('gpu', '')}`",
        f"- NVCC: `{env.get('nvcc_version', '')}`",
        "",
        "## 1. `golx soup` (CPU vs Baseline CUDA vs New GPU)",
        "",
        "| ID | Rule | Soups (`max_gen`) | Threads | CPU (`soups/s`) | Baseline CUDA (`soups/s`) | New GPU (`soups/s`) | vs CPU | vs Baseline CUDA | Verified |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for b in report["soup_benchmarks"]:
        ver_str = "PASS" if (b["gpu"]["verified"] and b["cpu"]["verified"]) else "FAIL"
        if ver_str == "PASS" and not b["gpu_baseline"]["verified"]:
            ver_str = "PASS (CPU+GPU; legacy baseline failed odd-phase parity)"
        lines.append(
            f"| **{b['id']}** | `{b['rule']}` | {b['soups']:,} (`{b['max_gen']}`) | {b['threads']} | "
            f"{b['cpu']['median_soups_per_sec']:,.1f} ({b['cpu']['median_elapsed_sec']:.3f}s) | "
            f"{b['gpu_baseline']['median_soups_per_sec']:,.1f} ({b['gpu_baseline']['median_elapsed_sec']:.3f}s) | "
            f"**{b['gpu']['median_soups_per_sec']:,.1f}** ({b['gpu']['median_elapsed_sec']:.3f}s) | "
            f"**{b['speedup_vs_cpu']}x** | **{b['speedup_vs_baseline_cuda']}x** | "
            f"{ver_str} |"
        )

    lines.extend([
        "",
        "## 2. `golx gun` (CPU vs GPU)",
        "",
        "| ID | Rule & Mode | Candidates (`screen_gen`) | Threads | Guns Found | CPU (`cands/s`) | GPU (`cands/s`) | GPU vs CPU | Parity & Verified |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ])
    for b in report["gun_benchmarks"]:
        lines.append(
            f"| **{b['id']}** | `{b['rule']}` (`{b['gun_mode']}`, `{b['sym']}`) | {b['candidates_tested']:,} (`{b['screen_gen']}`) | "
            f"{b['threads']} | {b['gpu']['guns_found']} | "
            f"{b['cpu']['median_cands_per_sec']:,.1f} ({b['cpu']['median_elapsed_sec']:.3f}s) | "
            f"**{b['gpu']['median_cands_per_sec']:,.1f}** ({b['gpu']['median_elapsed_sec']:.3f}s) | "
            f"**{b['gpu_vs_cpu']}x** | {'PASS (exact)' if b['parity_exact'] and b['gpu']['verified'] else 'FAIL'} |"
        )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def gpu_soup_specs(quick: bool) -> List[Tuple[str, str, int, int, str]]:
    return [
        ("G1_soup_B3S23", "B3/S23", 20000 if quick else 100000, 25000, "gpubench_b3s23_"),
        ("G2_soup_INT_tlife", "B3/S2-i34q", 10000 if quick else 50000, 25000, "gpubench_tlife_"),
        ("G3_soup_INT_semiexp", "B2e3-jnqr8/S234cijrty", 400 if quick else 2000, 1000, "gpubench_semiexp_"),
    ]


def gpu_gun_specs(
    quick: bool, artifacts_dir: Path
) -> List[Tuple[str, str, str, str, int, str, int, int, Optional[Path]]]:
    gosper_inc_path = artifacts_dir / "gosper_incomplete.rle"
    gosper_inc_path.write_text(
        "x = 25, y = 9, rule = B3/S23\n"
        "24bo$22bobo$12b2o6b2o$11bo3bo4b2o$2o8bo5bo3b2o$2o8bo3bob2o4bobo$"
        "10bo5bo7bo$11bo3bo$12b2o!\n",
        encoding="utf-8",
    )

    gun_soup_n = 4096 if quick else 32768
    return [
        ("G4_gun_INT_soup", "B3/S2-i34q", "soup", "D2_+1", gun_soup_n, "m5_int_gun_", 512, 2048, None),
        ("G5_gun_B3S23_soup", "B3/S23", "soup", "C1", gun_soup_n, "gpubench_b3s23_gun_", 512, 2048, None),
        ("G6_gun_B3S23_reaction", "B3/S23", "reaction", "C1", 0, "", 256, 1024, gosper_inc_path),
    ]


def run_gpu_bench(args: argparse.Namespace) -> int:
    golx_bin = resolve_golx_bin(args.golx_bin)
    if golx_bin is None or not golx_bin.exists():
        print("[run_benchmarks] Could not find golx binary (pass --golx-bin).", file=sys.stderr)
        return 2

    out_dir = Path(args.out_dir) if args.out_dir else (REPO_ROOT / "results" / "gpu_bench")
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    artifacts_dir = out_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    nproc = os.cpu_count() or 1
    t_max = args.threads_max if args.threads_max > 0 else min(8, nproc)
    trials = max(1, args.trials)
    baseline_trials = max(1, args.baseline_trials)

    env_info = collect_env_info(golx_bin, threads_max=t_max)
    print(f"[gpu-bench] Using golx: {golx_bin}", flush=True)
    print(f"[gpu-bench] GPU: {env_info.get('gpu', 'none')}", flush=True)
    print(f"[gpu-bench] CPU: {env_info.get('cpu_model', env_info.get('machine', ''))} (threads_max={t_max})", flush=True)

    soup_benchmarks: List[Dict[str, Any]] = []
    for cid, rule, soups, max_gen, seed in gpu_soup_specs(args.quick):
        print(f"[gpu-bench] Running {cid} ({rule}, n={soups}, max_gen={max_gen})...", flush=True)
        res = _run_soup_gpu_case(cid, rule, soups, max_gen, seed, t_max, trials, baseline_trials, golx_bin, artifacts_dir)
        soup_benchmarks.append(res)
        print(
            f"  cpu={res['cpu']['median_soups_per_sec']} soups/s, "
            f"base_cuda={res['gpu_baseline']['median_soups_per_sec']} soups/s, "
            f"gpu={res['gpu']['median_soups_per_sec']} soups/s "
            f"(vs_cpu={res['speedup_vs_cpu']}x, vs_base={res['speedup_vs_baseline_cuda']}x)",
            flush=True,
        )

    gun_benchmarks: List[Dict[str, Any]] = []
    for cid, rule, gmode, sym, n_soups, seed, sgen, mgen, in_path in gpu_gun_specs(args.quick, artifacts_dir):
        print(f"[gpu-bench] Running {cid} ({rule}, mode={gmode}, sym={sym})...", flush=True)
        res = _run_gun_gpu_case(
            cid, rule, gmode, sym, n_soups, seed, sgen, mgen, t_max, trials, golx_bin, artifacts_dir, in_path
        )
        gun_benchmarks.append(res)
        print(
            f"  guns={res['gpu']['guns_found']} cpu={res['cpu']['median_cands_per_sec']} cands/s, "
            f"gpu={res['gpu']['median_cands_per_sec']} cands/s (gpu_vs_cpu={res['gpu_vs_cpu']}x)",
            flush=True,
        )

    report = {
        "environment": env_info,
        "quick_mode": args.quick,
        "trials": trials,
        "baseline_trials": baseline_trials,
        "soup_benchmarks": soup_benchmarks,
        "gun_benchmarks": gun_benchmarks,
    }
    json_out = out_dir / "gpu_benchmark_results.json"
    json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_out = out_dir / "gpu_benchmark_summary.md"
    write_gpu_summary_md(report, md_out)
    print(f"[gpu-bench] Wrote {json_out} and {md_out}", flush=True)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run controlled golx benchmarks locally, on GPU, or on Google Colab.")
    parser.add_argument("--mode", choices=["local", "colab", "gpu-bench"], default="local")
    parser.add_argument("--golx-bin", default="", help="Optional path to golx executable (auto-detected if omitted)")
    parser.add_argument("--out-dir", default="", help="Output directory for JSON/MD/artifacts")
    parser.add_argument("--benchmarks", default="all", help="Comma-separated list e.g. B1,B3,B6 or 'all'")
    parser.add_argument("--quick", action="store_true", help="Scaled-down smoke benchmark suite")
    parser.add_argument("--full", action="store_true", help="Full 1M/500k soup workload")
    parser.add_argument("--b1-soups", type=int, default=200000)
    parser.add_argument("--b2-soups", type=int, default=100000)
    parser.add_argument("--threads-max", type=int, default=0, help="0 = min(8, nproc)")
    parser.add_argument("--trials", type=int, default=3, help="Number of timed trials per gpu-bench config")
    parser.add_argument("--baseline-trials", type=int, default=1, help="Number of timed trials for --gpu-baseline")
    parser.add_argument("--colab-bin", default="/home/lenovo/.local/bin/colab")
    parser.add_argument("--colab-session", default="golx_bench")
    parser.add_argument("--colab-gpu", default="", help="Optional Colab GPU e.g. T4, L4")
    parser.add_argument("--colab-high-mem", action="store_true")

    args = parser.parse_args(argv)
    if args.mode == "local":
        return run_local(args)
    if args.mode == "gpu-bench":
        return run_gpu_bench(args)
    return run_colab(args)


if __name__ == "__main__":
    sys.exit(main())
