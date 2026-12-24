#!/usr/bin/env python3
"""Untimed profile option/argv and real public CLI parity test.

Usage: python3 tests/test_qualified_t4_profile.py <Release golx executable>
Run on POSIX. This does not allocate a CUDA context; it tests CPU CLI parity
with exactly the measured environment. Device acceptance is a separate test.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

if not __debug__:
    raise RuntimeError("Run this test without -O.")

PROFILE = Path(__file__).resolve().parents[1] / "scripts/run_qualified_t4.sh"
FLAGS = {
    "GOLX_EXPERIMENTAL_OR48": "1",
    "GOLX_GPU_FIXED_PROBE": "1",
    "GOLX_GPU_FIXED_WIDE": "1",
    "GOLX_GPU_PARK_WAITS": "1",
    "GOLX_GPU_PRODUCER_PREFIX": "1",
    "GOLX_GPU_R24_CPU64": "1",
    "GOLX_GPU_RESIDENT24": "192",
    "GOLX_GPU_RESIDENT24_ASSIST": "1",
    "GOLX_GPU_RESIDENT24_PEEL": "1",
    "GOLX_GPU_RESIDENT24_REFILL": "1",
    "GOLX_GPU_RESIDENT24_WAKE": "1",
    "GOLX_GPU_SOUP_FLEET": "1",
    "GOLX_GPU_SOUP_PHASE_ATLAS": "1",
    "GOLX_GPU_SOUP_SPARSE48": "1",
    "GOLX_GUN_ADAPTIVE_ROWS": "1",
    "GOLX_GUN_CLI_SINGLE_QUEUE": "1",
    "GOLX_GUN_COMPACT_MOTION": "1",
    "GOLX_GUN_FLIGHT": "1",
    "GOLX_GUN_FLIGHT_MIXED": "1",
    "GOLX_GUN_REACTION_CP_MEMO": "1",
    "GOLX_GUN_STREAM_SPLICE": "1",
    "GOLX_GUN_WIDE_WITNESS": "1",
    "GOLX_SOUP_CLI_PREPROBE_TWO_QUEUES": "1",
}
assert len(FLAGS) == 23
base = {k: v for k, v in os.environ.items()
        if not k.startswith(("GOLX_", "CUDA_"))}
base.pop("GOL_DESKTOP_PROGRESS", None)
argv = ["", "--some-flag", "arg with spaces", "中文"]
probe = [sys.executable, "-c",
         "import json,os,sys; print(json.dumps([dict(os.environ),sys.argv[1:]]))",
         *argv]

def run_probe(env):
    result = subprocess.run([PROFILE, *probe], env=env, check=True,
                            capture_output=True, text=True)
    values, args = json.loads(result.stdout)
    assert args == argv, (args, argv)
    return {k: v for k, v in values.items()
            if k.startswith(("GOLX_", "CUDA_"))}

assert run_probe(base) == FLAGS
for explicit in ("0", "", "custom value"):
    provided = dict.fromkeys(FLAGS, explicit)
    provided.update(CUDA_DEVICE_MAX_CONNECTIONS="4",
                    CUDA_DEVICE_MAX_COPY_CONNECTIONS="",
                    CUDA_MODULE_LOADING="EAGER",
                    GOLX_GPU_SOUP_FOREST="0",
                    GOLX_GPU_RESIDENT24_PLANES="0")
    assert run_probe({**base, **provided}) == provided
assert subprocess.run([PROFILE], env=base, capture_output=True).returncode == 2
assert subprocess.run([PROFILE, sys.executable, "-c", "raise SystemExit(7)"],
                      env=base, capture_output=True).returncode == 7

if len(sys.argv) != 2:
    raise SystemExit(__doc__)
binary = Path(sys.argv[1]).resolve()
assert binary.is_file()
def cli(prefix, env, rule, output):
    args = [binary, "soup", "--rule", rule, "--sym", "C1", "-n", "32",
            "--max-gen", "192", "--threads", "1", "--backend", "cpu",
            "--sample-count", "32", "-s", "profile integration QA", "--json", output]
    result = subprocess.run([*prefix, *args], env=env, check=True,
                            capture_output=True, text=True, timeout=120)
    assert "backend=cpu" in result.stdout.splitlines()[0]
    data = json.loads(output.read_text())
    del data["elapsed_sec"], data["soups_per_sec"]
    assert len(data["sample_censuses"]) == 32
    return data

with tempfile.TemporaryDirectory(prefix="golx-profile-") as tmp:
    out = Path(tmp) / "result.json"
    for rule in ("B3/S23", "B3/S2-i34q", "B2e3-jnqr8/S234cijrty"):
        actual = cli([PROFILE], base, rule, out)
        expected = cli([], {**base, **FLAGS}, rule, out)
        assert actual == expected, rule
        print(rule, "32 complete index maps: exact")

print("PROFILE23_DEFAULTS_OVERRIDE_ARGV_EXIT_AND_NATIVE_CLI_EXACT")
