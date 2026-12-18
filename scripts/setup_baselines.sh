#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BASELINES_DIR="$REPO_ROOT/baselines"
NPROC="$(nproc)"

mkdir -p "$BASELINES_DIR"

ensure_repo() {
    local name="$1"
    local url="$2"
    local target="$3"
    if [ -d "$target/.git" ]; then
        return 0
    fi
    echo "[setup_baselines.sh] $target not found; cloning $name from $url..."
    rm -rf "$target"
    if ! git clone --recursive --depth 1 "$url" "$target"; then
        echo "[setup_baselines.sh] ERROR: Failed cloning $url." >&2
        if grep -qi microsoft /proc/version 2>/dev/null; then
            echo "[setup_baselines.sh] HINT: On WSL2 where github.com is blocked, run scripts/setup_baselines.ps1 on Windows first." >&2
        fi
        exit 1
    fi
}

ensure_repo "dr" "https://github.com/Matthias-Merzenich/dr.git" "$BASELINES_DIR/dr"
ensure_repo "drift" "https://github.com/LuveelVoom/drift.git" "$BASELINES_DIR/drift"
ensure_repo "apgmera" "https://gitlab.com/apgoucher/apgmera.git" "$BASELINES_DIR/apgmera"
ensure_repo "ikpx2" "https://gitlab.com/apgoucher/ikpx2.git" "$BASELINES_DIR/ikpx2"

echo "[setup_baselines.sh] Normalizing CRLF -> LF on baseline build scripts..."
find "$BASELINES_DIR" -maxdepth 4 -type f \( \
    -name "*.sh" -o -name "configure" -o -name "Makefile" -o -name "makefile*" -o -name "*.mk" -o -name "*.in" -o -name "*.py" -o -name "VERSION*" \
\) -exec sed -i 's/\r$//' {} +
find "$BASELINES_DIR/ikpx2" -path "*/scripts/*" -type f -exec sed -i 's/\r$//' {} +

# ---------------------------------------------------------------------------
# 1. dr (Dean Hickerson / Matthias Merzenich)
# ---------------------------------------------------------------------------
echo "[setup_baselines.sh] Building dr..."
DR_DIR="$BASELINES_DIR/dr"
if [ ! -f "$DR_DIR/dr.c" ]; then
    echo "[setup_baselines.sh] ERROR: Missing $DR_DIR/dr.c" >&2
    exit 1
fi
(
    cd "$DR_DIR"
    gcc -O3 -w -std=gnu89 -include stdlib.h -include string.h -include ctype.h dr.c -o dr
)
echo "[setup_baselines.sh] Built $DR_DIR/dr"

# ---------------------------------------------------------------------------
# 2. drift (LuveelVoom/drift)
# ---------------------------------------------------------------------------
echo "[setup_baselines.sh] Building drift..."
DRIFT_DIR="$BASELINES_DIR/drift/drift"
if [ ! -f "$DRIFT_DIR/Makefile" ]; then
    echo "[setup_baselines.sh] ERROR: Missing $DRIFT_DIR/Makefile" >&2
    exit 1
fi
(
    cd "$DRIFT_DIR"
    make -j"$NPROC"
)
echo "[setup_baselines.sh] Built $DRIFT_DIR/drift"

# ---------------------------------------------------------------------------
# 3. apgmera (apgluxe for b3s23 and b3s2-i34q)
# ---------------------------------------------------------------------------
echo "[setup_baselines.sh] Building apgmera (apgluxe_b3s23 & apgluxe_b3s2_i34q)..."
APG_DIR="$BASELINES_DIR/apgmera"
if [ ! -f "$APG_DIR/mkparams.py" ]; then
    echo "[setup_baselines.sh] ERROR: Missing $APG_DIR/mkparams.py" >&2
    exit 1
fi
build_apgluxe_variant() {
    local rule="$1"
    local sym="$2"
    local out_bin="$3"
    if [ "${FORCE_REBUILD:-0}" != "1" ] && [ -x "$APG_DIR/$out_bin" ]; then
        echo "[setup_baselines.sh] $APG_DIR/$out_bin already built (set FORCE_REBUILD=1 to rebuild)."
        return 0
    fi
    (
        cd "$APG_DIR"
        rm -f .depend main.o includes/params.h
        make clean >/dev/null 2>&1 || true
        rm -rf lifelib/avxlife/lifelogic
        python3 mkparams.py "$rule" "$sym" false
        make -j"$NPROC"
        cp -f apgluxe "$out_bin"
    )
    echo "[setup_baselines.sh] Built $APG_DIR/$out_bin"
}

build_apgluxe_variant "b3s23" "C1" "apgluxe_b3s23"
build_apgluxe_variant "b3s2-i34q" "C1" "apgluxe_b3s2_i34q"

# ---------------------------------------------------------------------------
# 4. ikpx2 (kissat + cadical + ikpx2_b3s23 & ikpx2_b3s2_i34q)
# ---------------------------------------------------------------------------
echo "[setup_baselines.sh] Building ikpx2 (kissat, cadical, ikpx2_b3s23, ikpx2_b3s2_i34q)..."
IKPX_DIR="$BASELINES_DIR/ikpx2"
if [ ! -d "$IKPX_DIR/src" ]; then
    echo "[setup_baselines.sh] ERROR: Missing $IKPX_DIR/src" >&2
    exit 1
fi

(
    cd "$IKPX_DIR"
    mkdir -p solvers

    if [ ! -f "solvers/libkissat5.a" ]; then
        echo "[setup_baselines.sh] Building kissat..."
        (
            cd kissat
            rm -rf build
            ./configure -s --extreme --sat
            make -C build -j"$NPROC" libkissat.a
        )
        cp -f kissat/build/libkissat.a solvers/libkissat5.a
    fi

    if [ ! -f "solvers/libcadical5.a" ]; then
        echo "[setup_baselines.sh] Building cadical..."
        (
            cd cadical
            rm -rf build
            if ! grep -q '<stddef.h>' src/reap.hpp; then
                sed -i 's/^class/#include <stddef.h>\nclass/' src/reap.hpp
            fi
            ./configure -s --competition
            make -C build -j"$NPROC" libcadical.a
        )
        cp -f cadical/build/libcadical.a solvers/libcadical5.a
    fi

    cp -f solvers/libkissat5.a solvers/libkissat.a
    cp -f solvers/libcadical5.a solvers/libcadical.a

    build_ikpx2_variant() {
        local rule="$1"
        local out_bin="$2"
        if [ "${FORCE_REBUILD:-0}" != "1" ] && [ -x "$IKPX_DIR/$out_bin" ]; then
            echo "[setup_baselines.sh] $IKPX_DIR/$out_bin already built (set FORCE_REBUILD=1 to rebuild)."
            return 0
        fi
        (
            cd apgmera
            rm -rf lifelib/avxlife/lifelogic
            python3 mkparams.py "$rule" "ikpx2_stdin"
        )
        g++ -O3 -Wall -Wextra -march=native --std=c++11 -Lsolvers \
            apgmera/includes/md5.cpp apgmera/includes/happyhttp.cpp src/main.cpp \
            -lkissat -lcadical -pthread -o "$out_bin"
        echo "[setup_baselines.sh] Built $IKPX_DIR/$out_bin"
    }

    build_ikpx2_variant "b3s23" "ikpx2_b3s23"
    build_ikpx2_variant "b3s2-i34q" "ikpx2_b3s2_i34q"
    cp -f ikpx2_b3s23 ikpx2
)

echo "[setup_baselines.sh] All 4 upstream baselines built successfully."
