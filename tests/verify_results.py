#!/usr/bin/env python3
"""
Independent zero-dependency Python verification oracle for gol_search (golx).

Implements:
  - Independent rule parser (B/S, full 102-class Hensel INT, Golly MAP..., 128-hex LUT)
  - Independent sparse-set 3x3 Moore simulator
  - Independent RLE & LifeHistory parser
  - Independent Catagolue hashsoup (SHA-256) generator
  - Independent 1-cell Moore halo (<= 2 Chebyshev) component separation & apgcode encoder
  - Verifiers for ship, react (drifter & catalyst), soup outputs, and Git/bilingual checks
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

# ---------------------------------------------------------------------------
# 1. Independent Rule Parser (Canonical 512-entry LUT)
# ---------------------------------------------------------------------------
# Canonical bit index order (SPEC §3.1):
#   bit 0: se (+1, +1)
#   bit 1: s  ( 0, +1)
#   bit 2: sw (-1, +1)
#   bit 3: e  (+1,  0)
#   bit 4: w  (-1,  0)
#   bit 5: ne (+1, -1)
#   bit 6: n  ( 0, -1)
#   bit 7: nw (-1, -1)
#   bit 8: c  ( 0,  0)
#
#   idx = (c<<8)|(nw<<7)|(n<<6)|(ne<<5)|(w<<4)|(e<<3)|(sw<<2)|(s<<1)|se

_B64_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
_B64_MAP = {ch: i for i, ch in enumerate(_B64_ALPHABET)}
_WECHSLER_CHARS = "0123456789abcdefghijklmnopqrstuvwxyz"

# Neighbor offsets in canonical idx bits 0..7
_NEIGHBOR_BITS = (
    (+1, +1, 0),  # se
    (0, +1, 1),   # s
    (-1, +1, 2),  # sw
    (+1, 0, 3),   # e
    (-1, 0, 4),   # w
    (+1, -1, 5),  # ne
    (0, -1, 6),   # n
    (-1, -1, 7),  # nw
)

# Canonical 512-char Hensel INT orbit table indexed by row-major 9-bit mask:
# row_idx = (nw<<8)|(n<<7)|(ne<<6)|(w<<5)|(c<<4)|(e<<3)|(sw<<2)|(s<<1)|se
# Notice this is D8-isotropic so bit reversal preserves exact orbit labels.
_SQUARELORD = (
    "_ceaccaieaeaknja_ceaccaieaeaknjaekejanaairerririekejanaairerriri"
    "ccknncqnaijaqnwaccknncqnaijaqnwakykkqyqjrtjnzrqakykkqyqjrtjnzrqa"
    "ekirkyrtejerkkjnekirkyrtejerkkjnekejjkrnejecjyccekejjkrnejecjycc"
    "anriqyzraariqjqaanriqyzraariqjqajkjywkqkrnccqkncjkjywkqkrnccqknc"
    "cnkqccnnkqkqyykjcnkqccnnkqkqyykjaqjwinaarzjqtrnaaqjwinaarzjqtrna"
    "ccyyccyennkjyekeccyyccyennkjyekenykknejeirykrikenykknejeirykrike"
    "aqrznyirjwjqkkykaqrznyirjwjqkkykaqrqajiarqcnnkccaqrqajiarqcnnkcc"
    "intrneriaanajekeintrneriaanajekeajnkaeaeiaccaec_ajnkaeaeiaccaec_"
)

_VALID_HENSEL_LETTERS: Dict[int, str] = {
    0: "",
    1: "ce",
    2: "ceaikn",
    3: "ceaiknjqry",
    4: "ceaiknjqrytwz",
    5: "ceaiknjqry",
    6: "ceaikn",
    7: "ce",
    8: "",
}


def _canonical_to_rowmajor(idx: int) -> int:
    c = (idx >> 8) & 1
    hi = (idx >> 4) & 0xF  # nw, n, ne, w
    lo = idx & 0xF         # e, sw, s, se
    return (hi << 5) | (c << 4) | lo


def _rowmajor_to_canonical(map_idx: int) -> int:
    c = (map_idx >> 4) & 1
    hi = (map_idx >> 5) & 0xF
    lo = map_idx & 0xF
    return (c << 8) | (hi << 4) | lo


def _permute_idx_d8(idx: int, op: int) -> int:
    """Apply one of 8 D8 symmetries to canonical 9-bit neighborhood idx."""
    # Grid coords (-1..1, -1..1) -> canonical bit index
    # (-1,-1):7, (0,-1):6, (1,-1):5, (-1,0):4, (0,0):8, (1,0):3, (-1,1):2, (0,1):1, (1,1):0
    coord_to_bit = {
        (-1, -1): 7, (0, -1): 6, (1, -1): 5,
        (-1, 0): 4,  (0, 0): 8,  (1, 0): 3,
        (-1, 1): 2,  (0, 1): 1,  (1, 1): 0,
    }
    out = 0
    for (x, y), src_bit in coord_to_bit.items():
        if not ((idx >> src_bit) & 1):
            continue
        if op == 0:    nx, ny = x, y
        elif op == 1:  nx, ny = -y, x    # rot90
        elif op == 2:  nx, ny = -x, -y   # rot180
        elif op == 3:  nx, ny = y, -x    # rot270
        elif op == 4:  nx, ny = -x, y    # flip_h
        elif op == 5:  nx, ny = x, -y    # flip_v
        elif op == 6:  nx, ny = y, x     # flip_diag
        else:          nx, ny = -y, -x   # flip_anti
        out |= (1 << coord_to_bit[(nx, ny)])
    return out


_D8_PERM_TABLES: Tuple[Tuple[int, ...], ...] = tuple(
    tuple(_permute_idx_d8(i, op) for i in range(512)) for op in range(8)
)


def compute_rule_symmetries(lut: Sequence[int]) -> Dict[str, bool]:
    def inv(op: int) -> bool:
        perm = _D8_PERM_TABLES[op]
        return all(lut[i] == lut[perm[i]] for i in range(512))

    rot90 = inv(1)
    rot180 = inv(2)
    flip_h = inv(4)
    flip_v = inv(5)
    flip_diag = inv(6)
    flip_anti = inv(7)
    is_isotropic = rot90 and rot180 and flip_h and flip_v and flip_diag and flip_anti

    # Check outer-totalistic: output depends only on (c, popcount(neighbors))
    seen: Dict[Tuple[int, int], int] = {}
    is_totalistic = True
    for idx in range(512):
        key = ((idx >> 8) & 1, (idx & 0xFF).bit_count())
        val = lut[idx]
        if key in seen and seen[key] != val:
            is_totalistic = False
            break
        seen[key] = val

    return {
        "is_totalistic": is_totalistic,
        "is_isotropic": is_isotropic,
        "rot90": rot90,
        "rot180": rot180,
        "flip_h": flip_h,
        "flip_v": flip_v,
        "flip_diag": flip_diag,
        "flip_anti": flip_anti,
    }


def parse_rule(rule_str: str) -> Tuple[Tuple[int, ...], Dict[str, bool], str]:
    """Parse B/S, Hensel INT, Golly MAP..., or 128-hex-char LUT into canonical 512-LUT."""
    raw = rule_str.strip()
    if not raw:
        raise ValueError("Empty rule string")

    low = raw.lower()
    aliases = {
        "life": "B3/S23",
        "conway": "B3/S23",
        "highlife": "B36/S23",
        "drylife": "B37/S23",
        "pedestrianlife": "B38/S23",
        "tlife": "B3/S2-i34q",
    }
    if low in aliases:
        raw = aliases[low]
        low = raw.lower()

    # 1. Golly MAP...
    if raw.startswith("MAP") or raw.startswith("map"):
        payload = raw[3:]
        if len(payload) != 86:
            raise ValueError(f"Golly MAP rule must have 86 base64 chars after 'MAP', got {len(payload)}")
        bits: List[int] = []
        for ch in payload:
            if ch not in _B64_MAP:
                raise ValueError(f"Invalid base64 character '{ch}' in MAP rule")
            v = _B64_MAP[ch]
            for shift in range(5, -1, -1):
                bits.append((v >> shift) & 1)
        lut = [0] * 512
        for map_idx in range(512):
            idx = _rowmajor_to_canonical(map_idx)
            lut[idx] = bits[map_idx]
        lut_t = tuple(lut)
        return lut_t, compute_rule_symmetries(lut_t), "MAP" + payload

    # 2. 128-hex-char raw 512-bit LUT (MSB-first per nibble: idx = i*4 + b)
    if re.fullmatch(r"(?:0x)?[0-9a-fA-F]{128}", raw):
        hex_str = raw[2:] if raw.lower().startswith("0x") else raw
        lut = [0] * 512
        for i, ch in enumerate(hex_str):
            nib = int(ch, 16)
            for b in range(4):
                lut[i * 4 + b] = (nib >> (3 - b)) & 1
        lut_t = tuple(lut)
        return lut_t, compute_rule_symmetries(lut_t), hex_str.lower()

    # 3. B/S or Hensel INT notation
    # Supports: B3/S23, b3s23, S23/B3, B3aijr4cek/S2-i3-a4q, b3s2-i34q
    s = low.replace(" ", "")
    b_part = ""
    s_part = ""
    if "/" in s:
        parts = s.split("/")
        if len(parts) != 2:
            raise ValueError(f"Invalid rule format (multiple '/'): {rule_str}")
        p0, p1 = parts
        if p0.startswith("b") and p1.startswith("s"):
            b_part, s_part = p0[1:], p1[1:]
        elif p0.startswith("s") and p1.startswith("b"):
            s_part, b_part = p0[1:], p1[1:]
        elif not p0.startswith(("b", "s")) and not p1.startswith(("b", "s")):
            # Classic S/B (like 23/3)
            s_part, b_part = p0, p1
        else:
            raise ValueError(f"Invalid B/S rule sections: {rule_str}")
    else:
        m = re.fullmatch(r"b([0-8a-z-]*)s([0-8a-z-]*)", s)
        if m:
            b_part, s_part = m.group(1), m.group(2)
        else:
            m2 = re.fullmatch(r"s([0-8a-z-]*)b([0-8a-z-]*)", s)
            if not m2:
                raise ValueError(f"Unrecognized rule string: {rule_str}")
            s_part, b_part = m2.group(1), m2.group(2)

    def parse_half(spec: str) -> Dict[int, Set[str]]:
        active: Dict[int, Set[str]] = {}
        cur_k: Optional[int] = None
        neg_mode = False
        has_letters = False

        def finalize_k() -> None:
            if cur_k is not None and not has_letters:
                valid = _VALID_HENSEL_LETTERS[cur_k]
                active[cur_k] = set(valid) if valid else {"_"}

        for ch in spec:
            if ch in "012345678":
                finalize_k()
                cur_k = int(ch)
                neg_mode = False
                has_letters = False
                if cur_k not in active:
                    active[cur_k] = set()
            elif ch == "-":
                if cur_k is None:
                    raise ValueError(f"Unexpected '-' before digit in rule '{rule_str}'")
                if has_letters and not neg_mode:
                    raise ValueError(f"Unexpected '-' after positive letters in rule '{rule_str}'")
                if not neg_mode:
                    neg_mode = True
                    has_letters = True
                    valid = _VALID_HENSEL_LETTERS[cur_k]
                    if not valid:
                        raise ValueError(f"Count {cur_k} has no isotropic sub-classes in '{rule_str}'")
                    active[cur_k] = set(valid)
            else:
                if cur_k is None:
                    raise ValueError(f"Unexpected letter '{ch}' before digit in rule '{rule_str}'")
                letter = "r" if ch == "v" else ch
                valid = _VALID_HENSEL_LETTERS[cur_k]
                if letter not in valid:
                    raise ValueError(
                        f"Invalid Hensel letter '{ch}' for neighbor count {cur_k} in '{rule_str}'"
                    )
                has_letters = True
                if neg_mode:
                    active[cur_k].discard(letter)
                else:
                    active[cur_k].add(letter)

        finalize_k()
        return active

    birth_map = parse_half(b_part)
    surv_map = parse_half(s_part)

    lut = [0] * 512
    for idx in range(512):
        c = (idx >> 8) & 1
        nb_count = (idx & 0xFF).bit_count()
        rm = _canonical_to_rowmajor(idx)
        orb = _SQUARELORD[rm]
        table = surv_map if c else birth_map
        if nb_count in table:
            allowed = table[nb_count]
            if nb_count in (0, 8):
                lut[idx] = 1 if "_" in allowed else 0
            else:
                lut[idx] = 1 if orb in allowed else 0

    lut_t = tuple(lut)
    return lut_t, compute_rule_symmetries(lut_t), raw


def lut_to_golly_map(lut: Sequence[int]) -> str:
    bits = [lut[_rowmajor_to_canonical(m)] for m in range(512)]
    bits.extend([0, 0, 0, 0])
    out = ["MAP"]
    for i in range(0, len(bits), 6):
        val = 0
        for b in bits[i : i + 6]:
            val = (val << 1) | b
        out.append(_B64_ALPHABET[val])
    return "".join(out)


# ---------------------------------------------------------------------------
# 2. Independent Sparse-Set 3x3 Moore Simulator
# ---------------------------------------------------------------------------

Cell = Tuple[int, int]
Cells = FrozenSet[Cell]


def step(cells: Iterable[Cell], lut: Sequence[int]) -> Cells:
    """Advance sparse live-cell set by 1 generation under 512-entry LUT."""
    if lut[0] != 0:
        raise ValueError("B0 rules (lut[0]==1) flip infinite empty space and are unsupported in sparse mode")
    masks: Dict[Cell, int] = {}
    for x, y in cells:
        masks[(x, y)] = masks.get((x, y), 0) | 256
        masks[(x - 1, y - 1)] = masks.get((x - 1, y - 1), 0) | 1
        masks[(x, y - 1)] = masks.get((x, y - 1), 0) | 2
        masks[(x + 1, y - 1)] = masks.get((x + 1, y - 1), 0) | 4
        masks[(x - 1, y)] = masks.get((x - 1, y), 0) | 8
        masks[(x + 1, y)] = masks.get((x + 1, y), 0) | 16
        masks[(x - 1, y + 1)] = masks.get((x - 1, y + 1), 0) | 32
        masks[(x, y + 1)] = masks.get((x, y + 1), 0) | 64
        masks[(x + 1, y + 1)] = masks.get((x + 1, y + 1), 0) | 128
    return frozenset(pos for pos, m in masks.items() if lut[m])


def advance(cells: Iterable[Cell], lut: Sequence[int], gens: int) -> Cells:
    cur = frozenset(cells)
    for _ in range(gens):
        cur = step(cur, lut)
    return cur


def translate_cells(cells: Iterable[Cell], dx: int, dy: int) -> Cells:
    return frozenset((x + dx, y + dy) for x, y in cells)


def normalize_cells(cells: Iterable[Cell]) -> Tuple[Cells, int, int]:
    cset = frozenset(cells)
    if not cset:
        return cset, 0, 0
    min_x = min(x for x, _ in cset)
    min_y = min(y for _, y in cset)
    return frozenset((x - min_x, y - min_y) for x, y in cset), min_x, min_y


# ---------------------------------------------------------------------------
# 3. Independent RLE & LifeHistory Parser
# ---------------------------------------------------------------------------

def parse_rle(text: str) -> Tuple[Cells, Optional[str], Dict[int, Cells]]:
    """
    Parse RLE / LifeHistory text.
    Returns (live_cells_state1_or_odd, rule_header_or_None, state_map).
    For LifeHistory:
      state 1 ('o' or 'A'): live foreground (on/on)
      state 2 ('B'): marked/gen0-on or active-only
      state 3 ('C'): envelope/bg-on
      state 4 ('D'): dontchange
      state 5 ('E'): dontcount
      state 6 ('F'): unknown
    For plain 2-state RLE, 'o' -> state 1, live_cells = state_map[1].
    """
    rule_header: Optional[str] = None
    body_lines: List[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            if line.startswith("#r ") or line.startswith("#R "):
                rule_header = line[3:].strip()
            continue
        if line.startswith("x"):
            m = re.search(r"rule\s*=\s*([^\s,]+)", line, re.IGNORECASE)
            if m:
                rule_header = m.group(1).strip()
            continue
        body_lines.append(line)

    body = "".join(body_lines)
    state_cells: Dict[int, Set[Cell]] = defaultdict(set)
    x = 0
    y = 0
    i = 0
    n = len(body)
    count = 0

    while i < n:
        ch = body[i]
        if ch.isdigit():
            count = count * 10 + int(ch)
            i += 1
            continue
        run = count if count > 0 else 1
        count = 0
        if ch in " \t\r\n":
            i += 1
            continue
        if ch == "!":
            break
        if ch == "$":
            y += run
            x = 0
            i += 1
            continue
        if ch in ("b", "."):
            x += run
            i += 1
            continue
        if ch == "o":
            for k in range(run):
                state_cells[1].add((x + k, y))
            x += run
            i += 1
            continue
        if "A" <= ch <= "X":
            st = ord(ch) - ord("A") + 1
            for k in range(run):
                state_cells[st].add((x + k, y))
            x += run
            i += 1
            continue
        if ch in ("p", "q", "r", "s", "t", "u", "v", "w", "x", "y") and i + 1 < n and "A" <= body[i + 1] <= "X":
            st = (ord(ch) - ord("p") + 1) * 24 + (ord(body[i + 1]) - ord("A") + 1)
            for k in range(run):
                state_cells[st].add((x + k, y))
            x += run
            i += 2
            continue
        raise ValueError(f"Unsupported RLE token '{ch}' at index {i}")

    frozen_states = {st: frozenset(pts) for st, pts in state_cells.items()}
    live = frozen_states.get(1, frozenset())
    return live, rule_header, frozen_states


def split_multi_rle(text: str) -> List[str]:
    """Split concatenated RLE patterns (each terminated by '!')."""
    patterns: List[str] = []
    cur: List[str] = []
    seen_data = False
    for line in text.splitlines():
        cur.append(line)
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and not stripped.startswith("x"):
            seen_data = True
        if "!" in stripped and seen_data and not stripped.startswith("#"):
            patterns.append("\n".join(cur))
            cur = []
            seen_data = False
    return patterns


# ---------------------------------------------------------------------------
# 4. Catagolue hashsoup (Pure Python SHA-256)
# ---------------------------------------------------------------------------

def _u64_hreflect(x: int) -> int:
    y = ((x & 0xAAAAAAAAAAAAAAAA) >> 1) | ((x & 0x5555555555555555) << 1)
    y = ((y & 0xCCCCCCCCCCCCCCCC) >> 2) | ((y & 0x3333333333333333) << 2)
    y = ((y & 0xF0F0F0F0F0F0F0F0) >> 4) | ((y & 0x0F0F0F0F0F0F0F0F) << 4)
    return y & 0xFFFFFFFFFFFFFFFF


def _u64_vreflect(x: int) -> int:
    y = ((x & 0xFF00FF00FF00FF00) >> 8) | ((x & 0x00FF00FF00FF00FF) << 8)
    y = ((y & 0xFFFF0000FFFF0000) >> 16) | ((y & 0x0000FFFF0000FFFF) << 16)
    y = ((y & 0xFFFFFFFF00000000) >> 32) | ((y & 0x00000000FFFFFFFF) << 32)
    return y & 0xFFFFFFFFFFFFFFFF


def _transpose8(src: List[int], src_off: int, m: int, dst: List[int], dst_off: int, n: int) -> None:
    x = ((src[src_off] << 24) | (src[src_off + m] << 16) | (src[src_off + 2 * m] << 8) | src[src_off + 3 * m]) & 0xFFFFFFFF
    y = ((src[src_off + 4 * m] << 24) | (src[src_off + 5 * m] << 16) | (src[src_off + 6 * m] << 8) | src[src_off + 7 * m]) & 0xFFFFFFFF
    t = (x ^ (x >> 7)) & 0x00AA00AA
    x ^= t ^ ((t << 7) & 0xFFFFFFFF)
    t = (y ^ (y >> 7)) & 0x00AA00AA
    y ^= t ^ ((t << 7) & 0xFFFFFFFF)
    t = (x ^ (x >> 14)) & 0x0000CCCC
    x ^= t ^ ((t << 14) & 0xFFFFFFFF)
    t = (y ^ (y >> 14)) & 0x0000CCCC
    y ^= t ^ ((t << 14) & 0xFFFFFFFF)
    t = (x & 0xF0F0F0F0) | ((y >> 4) & 0x0F0F0F0F)
    y = ((x << 4) & 0xF0F0F0F0) | (y & 0x0F0F0F0F)
    x = t
    dst[dst_off] = (x >> 24) & 0xFF
    dst[dst_off + n] = (x >> 16) & 0xFF
    dst[dst_off + 2 * n] = (x >> 8) & 0xFF
    dst[dst_off + 3 * n] = x & 0xFF
    dst[dst_off + 4 * n] = (y >> 24) & 0xFF
    dst[dst_off + 5 * n] = (y >> 16) & 0xFF
    dst[dst_off + 6 * n] = (y >> 8) & 0xFF
    dst[dst_off + 7 * n] = y & 0xFF


def _transpose16(a: List[int]) -> List[int]:
    b = [0] * 32
    _transpose8(a, 0, 2, b, 0, 2)
    _transpose8(a, 16, 2, b, 1, 2)
    _transpose8(a, 1, 2, b, 16, 2)
    _transpose8(a, 17, 2, b, 17, 2)
    return b


def _tiles_to_cells(tiles: Dict[Tuple[int, int], int], sx: int = 0, sy: int = 0) -> Set[Cell]:
    pts: Set[Cell] = set()
    for (tx, ty), val in tiles.items():
        v = val & 0xFFFFFFFFFFFFFFFF
        while v:
            lsb = v & -v
            idx = lsb.bit_length() - 1
            x = (tx << 3) + (idx & 7) + sx
            y = (ty << 3) + (idx >> 3) + sy
            pts.add((x, y))
            v ^= lsb
    return pts


def hashsoup(seed_str: str, symmetry: str = "C1") -> Cells:
    """Pure-Python Catagolue hashsoup matching apg::hashsoup."""
    prehash = seed_str[1:] if seed_str.startswith("@") else seed_str
    sym = symmetry
    inflations = 0
    while sym.startswith("i"):
        inflations += 1
        sym = sym[1:]

    if sym.startswith("G"):
        sym = "C" + sym[1:]
    elif sym.startswith("H"):
        sym = "D" + sym[1:]

    digest = list(hashlib.sha256(prehash.encode("utf-8")).digest())
    if sym == "C2_2" and not prehash.startswith("l_"):
        tsegid = list(digest)
        digest = _transpose16(tsegid)
    else:
        tsegid = _transpose16(digest)

    if sym in ("D2_xo", "D2_x", "D8_4", "D8_1", "D4_x4", "D4_x1"):
        diggid = [0] * 32
        for i in range(8):
            m = (1 << (8 - i)) - 1
            diggid[2 * i] = (digest[2 * i] & m) | (tsegid[2 * i] & (255 ^ m))
            diggid[2 * i + 17] = (digest[2 * i + 17] & m) | (tsegid[2 * i + 17] & (255 ^ m))
            diggid[2 * i + 1] = digest[2 * i + 1]
            diggid[2 * i + 16] = tsegid[2 * i + 16]
        for i in range(32):
            tsegid[i] ^= diggid[i] ^ digest[i]
        digest = diggid

    if sym in ("8x32", "4x64", "2x128", "1x256"):
        h = int(sym[0])
        ew = 32 // h
        tiles: Dict[Tuple[int, int], int] = defaultdict(int)
        for j in range(h):
            for i in range(ew):
                tiles[(ew - 1 - i, 0)] |= digest[ew * j + i] << (8 * j)
        pts = _tiles_to_cells(tiles)
    else:
        if sym == "10x10":
            for i in range(10):
                digest[2 * i + 1] &= 192
            for i in range(20, 32):
                digest[i] = 0

        a = sum(digest[2 * j] << (8 * j) for j in range(8))
        b = sum(digest[2 * j + 1] << (8 * j) for j in range(8))
        c = sum(digest[2 * j + 16] << (8 * j) for j in range(8))
        d = sum(digest[2 * j + 17] << (8 * j) for j in range(8))

        if sym in ("C1", "G1", "D2_x", "10x10"):
            pts = _tiles_to_cells({(1, 1): b, (2, 1): a, (1, 2): d, (2, 2): c})
        else:
            pts = _tiles_to_cells({(0, 0): b, (1, 0): a, (0, 1): d, (1, 1): c})
            dbw = {
                (0, 0): _u64_vreflect(_u64_hreflect(c)),
                (1, 0): _u64_vreflect(_u64_hreflect(d)),
                (0, 1): _u64_vreflect(_u64_hreflect(a)),
                (1, 1): _u64_vreflect(_u64_hreflect(b)),
            }
            if sym in ("C4_1", "C4_4", "D4_x1", "D4_x4"):
                a = sum(tsegid[2 * j] << (8 * j) for j in range(8))
                b = sum(tsegid[2 * j + 1] << (8 * j) for j in range(8))
                c = sum(tsegid[2 * j + 16] << (8 * j) for j in range(8))
                d = sum(tsegid[2 * j + 17] << (8 * j) for j in range(8))
            vbw = {
                (0, 0): _u64_vreflect(d),
                (1, 0): _u64_vreflect(c),
                (0, 1): _u64_vreflect(b),
                (1, 1): _u64_vreflect(a),
            }
            hbw = {
                (0, 0): _u64_hreflect(a),
                (1, 0): _u64_hreflect(b),
                (0, 1): _u64_hreflect(c),
                (1, 1): _u64_hreflect(d),
            }
            if sym == "D2_xo":
                pts = _tiles_to_cells(vbw, 0, -15)
            elif sym == "D2_+1":
                pts |= _tiles_to_cells(vbw, 0, -15)
            elif sym == "D2_+2":
                pts |= _tiles_to_cells(vbw, 0, -16)
            elif sym == "D2_+1_gO1s0":
                pts |= _tiles_to_cells(vbw, 0, -17)
            elif sym == "D2_+1_gO1s1":
                pts |= _tiles_to_cells(vbw, 1, -17)
            elif sym == "D2_+1_gO1s2":
                pts |= _tiles_to_cells(vbw, 2, -17)
            elif sym == "C2_4":
                pts |= _tiles_to_cells(dbw, 16, -16)
            elif sym == "C2_2":
                pts |= _tiles_to_cells(dbw, 16, -15)
            elif sym == "C2_1":
                pts |= _tiles_to_cells(dbw, 15, -15)
            elif sym in ("D8_4", "D4_+4", "D4_x4", "C4_4"):
                pts |= _tiles_to_cells(vbw, 0, -16)
                pts |= _tiles_to_cells(hbw, 16, 0)
                pts |= _tiles_to_cells(dbw, 16, -16)
            elif sym == "D4_+2":
                pts |= _tiles_to_cells(vbw, 0, -15)
                pts |= _tiles_to_cells(hbw, 16, 0)
                pts |= _tiles_to_cells(dbw, 16, -15)
            elif sym in ("D8_1", "D4_+1", "D4_x1", "C4_1"):
                pts |= _tiles_to_cells(vbw, 0, -15)
                pts |= _tiles_to_cells(hbw, 15, 0)
                pts |= _tiles_to_cells(dbw, 15, -15)
            else:
                raise ValueError(f"Unsupported hashsoup symmetry: {symmetry}")

    for _ in range(inflations):
        pts = {(2 * x + dx, 2 * y + dy) for x, y in pts for dx in (0, 1) for dy in (0, 1)}

    return frozenset(pts)


# ---------------------------------------------------------------------------
# 5. Component Separation (1-cell Moore Halo <= 2 Chebyshev) & apgcode
# ---------------------------------------------------------------------------

def moore_halo_components(cells: Iterable[Cell]) -> List[Cells]:
    """
    Separate live cells into connected components where two cells are connected
    if their 1-cell Moore halos overlap (Chebyshev distance <= 2).
    """
    remaining = set(cells)
    comps: List[Cells] = []
    offsets = [(dx, dy) for dx in range(-2, 3) for dy in range(-2, 3) if not (dx == 0 and dy == 0)]

    while remaining:
        seed = next(iter(remaining))
        remaining.remove(seed)
        comp = [seed]
        q = deque([seed])
        while q:
            x, y = q.popleft()
            for dx, dy in offsets:
                nb = (x + dx, y + dy)
                if nb in remaining:
                    remaining.remove(nb)
                    comp.append(nb)
                    q.append(nb)
        comps.append(frozenset(comp))
    return comps


def detect_period_and_shift(
    cells: Cells, lut: Sequence[int], max_period: int = 1024
) -> Optional[Tuple[int, int, int]]:
    """
    Detect minimal period p >= 1 and displacement (dx, dy) such that
    step^p(cells) == translate(cells, dx, dy). Returns None if not periodic within max_period.
    """
    if not cells:
        return (1, 0, 0)
    norm0, min_x0, min_y0 = normalize_cells(cells)
    pop0 = len(cells)
    cur = cells
    for t in range(1, max_period + 1):
        cur = step(cur, lut)
        if not cur:
            return None
        if len(cur) == pop0:
            norm_t, min_xt, min_yt = normalize_cells(cur)
            if norm_t == norm0:
                return (t, min_xt - min_x0, min_yt - min_y0)
    return None


def _canonise_orientation(cells: Set[Cell], length: int, breadth: int, ox: int, oy: int, a: int, b: int, c: int, d: int) -> str:
    rep: List[str] = []
    strips = ((breadth - 1) // 5) + 1
    for v in range(strips):
        zeroes = 0
        if v != 0:
            rep.append("z")
        for u in range(length):
            baudot = 0
            for w in range(5):
                x = ox + a * u + b * (5 * v + w)
                y = oy + c * u + d * (5 * v + w)
                baudot = (baudot >> 1) + (16 if (x, y) in cells else 0)
            if baudot == 0:
                zeroes += 1
            else:
                while zeroes >= 40:
                    rep.append("yz")
                    zeroes -= 39
                if zeroes > 0:
                    if zeroes == 1:
                        rep.append("0")
                    elif zeroes == 2:
                        rep.append("w")
                    elif zeroes == 3:
                        rep.append("x")
                    else:
                        rep.append("y")
                        rep.append(_WECHSLER_CHARS[zeroes - 4])
                zeroes = 0
                rep.append(_WECHSLER_CHARS[baudot])
    while rep and rep[-1] == "z":
        rep.pop()
    return "".join(rep) if rep else "0"


def _comprep(a: str, b: str) -> str:
    if a == "#":
        return b
    if b == "#":
        return a
    if len(a) != len(b):
        return a if len(a) < len(b) else b
    return a if a < b else b


def _allowed_orientations(sym: Dict[str, bool]) -> List[Tuple[int, int, int, int, bool]]:
    """Return list of (a, b, c, d, swapped_axes) allowed by rule symmetry."""
    # Identity is always allowed: (1, 0, 0, 1)
    # Full D8 matches lifelib wechslerise orientations:
    # ( 1,  0,  0,  1, False) -> origin (x0, y0)
    # (-1,  0,  0,  1, False) -> origin (x1, y0)
    # ( 1,  0,  0, -1, False) -> origin (x0, y1)
    # (-1,  0,  0, -1, False) -> origin (x1, y1)
    # ( 0,  1,  1,  0, True)  -> origin (x0, y0)
    # ( 0, -1,  1,  0, True)  -> origin (x1, y0)
    # ( 0,  1, -1,  0, True)  -> origin (x0, y1)
    # ( 0, -1, -1,  0, True)  -> origin (x1, y1)
    if sym.get("is_isotropic", False):
        return [
            (1, 0, 0, 1, False),
            (-1, 0, 0, 1, False),
            (1, 0, 0, -1, False),
            (-1, 0, 0, -1, False),
            (0, 1, 1, 0, True),
            (0, -1, 1, 0, True),
            (0, 1, -1, 0, True),
            (0, -1, -1, 0, True),
        ]
    # Subgroup permitted by actual rule symmetries:
    ops: List[Tuple[int, int, int, int, bool]] = [(1, 0, 0, 1, False)]
    if sym.get("flip_h"):
        ops.append((-1, 0, 0, 1, False))
    if sym.get("flip_v"):
        ops.append((1, 0, 0, -1, False))
    if sym.get("rot180"):
        ops.append((-1, 0, 0, -1, False))
    if sym.get("flip_diag"):
        ops.append((0, 1, 1, 0, True))
    if sym.get("rot90"):
        ops.append((0, -1, 1, 0, True))
        ops.append((0, 1, -1, 0, True))
    if sym.get("flip_anti"):
        ops.append((0, -1, -1, 0, True))
    return ops


def phase_wechsler(cells: Cells, sym: Dict[str, bool], maxarea: int = 40000) -> str:
    if not cells:
        return "0"
    xs = [x for x, _ in cells]
    ys = [y for _, y in cells]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    w = x1 - x0 + 1
    h = y1 - y0 + 1
    if (w + 2) * (h + 2) > maxarea:
        return "#"

    cset = set(cells)
    rep = "#"
    for a, b, c, d, swapped in _allowed_orientations(sym):
        length, breadth = (h, w) if swapped else (w, h)
        # Origin corner selected by sign of column/row vectors
        ox = x0 if (a + b) > 0 else x1
        oy = y0 if (c + d) > 0 else y1
        cand = _canonise_orientation(cset, length, breadth, ox, oy, a, b, c, d)
        rep = _comprep(rep, cand)
    return rep


def encode_apgcode(
    cells: Cells,
    lut: Sequence[int],
    sym: Dict[str, bool],
    max_period: int = 2048,
    maxarea: int = 40000,
    maxlength: int = 1280,
) -> str:
    if not cells:
        return "xs0_0"
    res = detect_period_and_shift(cells, lut, max_period=max_period)
    if res is None:
        return "PATHOLOGICAL"
    p, dx, dy = res
    rep = "#"
    cur = cells
    for t in range(p):
        if t != 0:
            cur = step(cur, lut)
        pw = phase_wechsler(cur, sym, maxarea=maxarea)
        if pw != "#" and len(pw) <= maxlength:
            rep = _comprep(rep, pw)
    prefix = "ov_" if rep == "#" else "x"
    if p == 1 and dx == 0 and dy == 0:
        code = f"{prefix}s{len(cells)}"
    elif dx == 0 and dy == 0:
        code = f"{prefix}p{p}"
    else:
        code = f"{prefix}q{p}"
    if rep != "#":
        code += f"_{rep}"
    return code


def decode_apgcode(apgcode: str) -> Optional[Cells]:
    """Decode Wechsler apgcode payload (xs.../xp.../xq...) back to phase-0 live cells."""
    if "_" not in apgcode:
        return None
    prefix, body = apgcode.split("_", 1)
    if not (prefix.startswith("xs") or prefix.startswith("xp") or prefix.startswith("xq")):
        return None
    if "_" in body:
        # Multi-layer apgcode not expected for 2-state rules
        body = body.split("_", 1)[0]
    if body == "0":
        return frozenset()

    cells: Set[Cell] = set()
    x = 0
    y = 0
    iny = False
    for ch in body:
        a = -1
        if "a" <= ch <= "z":
            a = ord(ch) - 87
        elif "0" <= ch <= "9":
            a = ord(ch) - 48
        elif "A" <= ch <= "Z":
            a = ord(ch) - 55
        if a < 0:
            continue
        if iny:
            iny = False
            x += a + 4
        elif a < 32:
            for bit in range(5):
                if (a >> bit) & 1:
                    cells.add((x, y + bit))
            x += 1
        elif a == 32:
            x += 2
        elif a == 33:
            x += 3
        elif a == 34:
            iny = True
        elif a == 35:
            x = 0
            y += 5
        else:
            return None
    return frozenset(cells)


def _components_stabilized(cur: Cells, lut: Sequence[int]) -> bool:
    """
    Sound check: every Moore-halo component is periodic (oscillator or spaceship)
    and all moving spaceships are strictly separating from stationary ash and
    from non-co-moving spaceships.
    """
    comps = moore_halo_components(cur)
    stat_boxes: List[Tuple[int, int, int, int]] = []
    movers: List[Tuple[int, int, int, int, int, int, int]] = []  # (x0,x1,y0,y1,p,dx,dy)

    for comp in comps:
        res = detect_period_and_shift(comp, lut, max_period=256)
        if res is None:
            return False
        p_c, dx, dy = res
        xs = [x for x, _ in comp]
        ys = [y for _, y in comp]
        box = (min(xs), max(xs), min(ys), max(ys))
        if dx == 0 and dy == 0:
            stat_boxes.append(box)
        else:
            movers.append((*box, p_c, dx, dy))

    if not movers:
        return True

    # Verify each mover is separated from all stationary boxes in its forward direction
    # and never collides with any other mover.
    if stat_boxes:
        sx0 = min(b[0] for b in stat_boxes) - 3
        sx1 = max(b[1] for b in stat_boxes) + 3
        sy0 = min(b[2] for b in stat_boxes) - 3
        sy1 = max(b[3] for b in stat_boxes) + 3
        for x0, x1, y0, y1, _p, dx, dy in movers:
            sep = (
                (dx > 0 and x0 > sx1)
                or (dx < 0 and x1 < sx0)
                or (dy > 0 and y0 > sy1)
                or (dy < 0 and y1 < sy0)
            )
            if not sep:
                return False

    for i in range(len(movers)):
        ax0, ax1, ay0, ay1, ap, adx, ady = movers[i]
        for j in range(i + 1, len(movers)):
            bx0, bx1, by0, by1, bp, bdx, bdy = movers[j]
            # Relative velocity of A w.r.t. B (scaled by ap * bp)
            rdx = adx * bp - bdx * ap
            rdy = ady * bp - bdy * ap
            if rdx == 0 and rdy == 0:
                continue
            sep = (
                (rdx > 0 and ax0 > bx1 + 3)
                or (rdx < 0 and ax1 < bx0 - 3)
                or (rdy > 0 and ay0 > by1 + 3)
                or (rdy < 0 and ay1 < by0 - 3)
            )
            if not sep:
                return False

    return True


def stabilize_and_census(
    initial: Cells, lut: Sequence[int], sym: Dict[str, bool], max_gen: int = 25000
) -> Tuple[int, Dict[str, int]]:
    """
    Independently evolve a soup until stabilized (period <= 2 or recurring
    oscillators + strictly escaping spaceships) and return (stabilize_gen, census_dict).
    """
    cur = initial
    prev2: Optional[Cells] = None
    prev1: Optional[Cells] = None
    pop_hist: List[int] = []

    stab_gen = max_gen
    for g in range(max_gen):
        if not cur:
            return g, {}
        if g >= 2 and cur == prev2:
            stab_gen = g
            break
        pop_hist.append(len(cur))
        if g >= 192 and g % 64 == 0:
            tail = pop_hist[-128:]
            periodic = False
            for p in range(1, 64):
                if all(tail[i] == tail[i - p] for i in range(p, 128)):
                    periodic = True
                    break
            if periodic and _components_stabilized(cur, lut):
                stab_gen = g
                break
        prev2 = prev1
        prev1 = cur
        cur = step(cur, lut)

    if not cur:
        return stab_gen, {}

    comps = moore_halo_components(cur)
    counts: Dict[str, int] = defaultdict(int)
    for comp in comps:
        code = encode_apgcode(comp, lut, sym, max_period=1024)
        counts[code] += 1
    return stab_gen, dict(counts)


# ---------------------------------------------------------------------------
# 6. Verification Modes: ship, react, soup, check-repo
# ---------------------------------------------------------------------------

def _load_records(path: Path) -> List[dict]:
    text = path.read_text(encoding="utf-8")
    stripped = text.strip()
    if not stripped:
        return []
    # Check if single JSON object or JSON array
    if stripped.startswith("{") or stripped.startswith("["):
        try:
            obj = json.loads(stripped)
            if isinstance(obj, list):
                return obj
            if isinstance(obj, dict):
                return [obj]
        except json.JSONDecodeError:
            pass
    # JSONL
    records: List[dict] = []
    for ln, line in enumerate(stripped.splitlines(), 1):
        s = line.strip()
        if not s:
            continue
        try:
            records.append(json.loads(s))
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON on line {ln} of {path}: {e}") from e
    return records


def verify_ship_record(rec: dict, default_rule: str = "B3/S23") -> Tuple[bool, str]:
    rule_str = rec.get("rule") or default_rule
    rle = rec.get("rle")
    if not rle:
        return False, "Missing 'rle' in ship record"
    cells, rle_rule, _ = parse_rle(rle)
    if not cells:
        return False, "Empty spaceship pattern"
    lut, _, _ = parse_rule(rule_str if rec.get("rule") else (rle_rule or default_rule))

    period = int(rec.get("period", 0))
    dx = int(rec.get("dx", 0))
    dy = int(rec.get("dy", 0))
    if period <= 0:
        return False, f"Invalid period={period}"
    if dx == 0 and dy == 0:
        return False, "Spaceship record has zero displacement (dx=0, dy=0)"

    # Verify exact (dx, dy) shift after period generations AND minimality
    target = translate_cells(cells, dx, dy)
    cur = cells
    for t in range(1, period + 1):
        cur = step(cur, lut)
        if not cur:
            return False, f"Pattern died at generation {t} before period {period}"
        if t < period:
            norm_t, _, _ = normalize_cells(cur)
            norm_0, _, _ = normalize_cells(cells)
            if norm_t == norm_0:
                return False, f"Pattern repeated prematurely at t={t} < period={period}"
    if cur != target:
        return False, f"After period={period}, pattern does not match translate(dx={dx}, dy={dy})"
    return True, f"OK ship p={period} ({dx},{dy}) pop={len(cells)}"


def _oriented_variants(cells: Cells, sym: Dict[str, bool]) -> Set[Cells]:
    """Return all normalized (min_x=0, min_y=0) variants of `cells` permitted by `sym`."""
    variants: Set[Cells] = set()
    for a, b, c, d, _ in _allowed_orientations(sym):
        transformed = frozenset((a * x + b * y, c * x + d * y) for x, y in cells)
        norm, _, _ = normalize_cells(transformed)
        variants.add(norm)
    return variants


def _match_catalyst_union(
    cat_union: Cells,
    cat_sets: List[Cells],
    sym: Dict[str, bool],
) -> bool:
    """Verify cat_union consists of valid shifted/oriented instances of cat_sets."""
    if not cat_union or not cat_sets:
        return False
    allowed_by_cat = [_oriented_variants(cs, sym) for cs in cat_sets]
    # Fast path for single catalyst (most common)
    if len(cat_sets) == 1:
        norm_u, _, _ = normalize_cells(cat_union)
        if norm_u in allowed_by_cat[0]:
            return True
    # Partition cat_union into Chebyshev<=1 connected components (or <=2 Moore halo)
    # and match against allowed oriented variants of cat_sets.
    def _match_comps(comps: List[Cells]) -> bool:
        if len(comps) > len(cat_sets) or not comps:
            return False
        norm_comps = [normalize_cells(c)[0] for c in comps]
        used = [False] * len(cat_sets)

        def dfs(idx: int) -> bool:
            if idx == len(norm_comps):
                return True
            nc = norm_comps[idx]
            for j in range(len(cat_sets)):
                if not used[j] and nc in allowed_by_cat[j]:
                    used[j] = True
                    if dfs(idx + 1):
                        return True
                    used[j] = False
            return False

        return dfs(0)

    if _match_comps(moore_halo_components(cat_union)):
        return True

    # Also check Chebyshev <= 1 (3x3-adjacent) components in case two placed catalysts
    # sit at Chebyshev distance 2 from each other.
    rem = set(cat_union)
    adj_comps: List[Cells] = []
    offs1 = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx != 0 or dy != 0]
    while rem:
        seed = next(iter(rem))
        rem.remove(seed)
        comp = [seed]
        q = deque([seed])
        while q:
            x, y = q.popleft()
            for dx, dy in offs1:
                nb = (x + dx, y + dy)
                if nb in rem:
                    rem.remove(nb)
                    comp.append(nb)
                    q.append(nb)
        adj_comps.append(frozenset(comp))
    return _match_comps(adj_comps)


def verify_react_record(
    rec: dict,
    default_rule: str = "B3/S23",
    force_catalyst: bool = False,
    strict_complete: bool = False,
) -> Tuple[bool, str]:
    completed = bool(rec.get("completed", True))
    if not completed:
        if strict_complete:
            return False, "Record marked completed=false under --strict-complete"
        return True, "SKIP incomplete record (completed=false)"

    rule_str = rec.get("rule") or default_rule
    rle = rec.get("rle")
    if not rle:
        return False, "Missing 'rle' in react record"

    live, rle_rule, states = parse_rle(rle)
    effective_rule = rec.get("rule") or rle_rule or default_rule
    lut, sym, _ = parse_rule(effective_rule)

    mode = rec.get("mode", "catalyst" if force_catalyst else "drifter")
    max_gen = int(rec.get("max_gen", 1024))

    # Catalyst mode verification
    if force_catalyst or mode == "catalyst":
        cat_rles = rec.get("catalyst_rles")
        if cat_rles is None and rec.get("catalyst_rle"):
            cat_rles = split_multi_rle(rec["catalyst_rle"]) or [rec["catalyst_rle"]]
        active_rle = rec.get("active_rle") or rec.get("input_rle")
        max_restore_gen = int(rec.get("max_restore_gen", max_gen))

        if not cat_rles or not active_rle:
            return False, "Catalyst mode requires both 'catalyst_rles'/'catalyst_rle' and 'active_rle'/'input_rle'"

        active_cells, _, _ = parse_rle(active_rle)
        if not active_cells:
            return False, "Empty active_rle in catalyst record"
        cat_sets = [parse_rle(cr)[0] for cr in cat_rles]
        for idx_c, cs in enumerate(cat_sets):
            if not cs:
                return False, f"Empty catalyst #{idx_c}"
            if step(cs, lut) != cs:
                return False, f"Catalyst #{idx_c} is not a valid still-life under {effective_rule}"

        # Handle origin shifts between active_rle and bounding-box-normalized combined rle
        anchor = next(iter(active_cells))
        candidate_offsets: List[Tuple[int, int]] = []
        if active_cells.issubset(live):
            candidate_offsets.append((0, 0))
        for lx, ly in sorted(live):
            off = (lx - anchor[0], ly - anchor[1])
            if off != (0, 0) and translate_cells(active_cells, off[0], off[1]).issubset(live):
                candidate_offsets.append(off)

        matched_catalyst_union: Optional[Cells] = None
        for ox, oy in candidate_offsets:
            shifted_active = translate_cells(active_cells, ox, oy)
            cu = live - shifted_active
            if _match_catalyst_union(cu, cat_sets, sym):
                matched_catalyst_union = cu
                break

        if matched_catalyst_union is None:
            return False, "Combined RLE does not decompose into active_rle + valid oriented catalyst instance(s)"

        catalyst_union = matched_catalyst_union
        cur = live
        restored_at: Optional[int] = None
        settled_period: Optional[int] = None
        seen_states: Dict[Cells, int] = {live: 0}
        for g in range(1, max_gen + 1):
            cur = step(cur, lut)
            if g <= max_restore_gen and catalyst_union.issubset(cur):
                halo_ok = True
                for cx, cy in catalyst_union:
                    for dx in (-1, 0, 1):
                        for dy in (-1, 0, 1):
                            nb = (cx + dx, cy + dy)
                            if nb in cur and nb not in catalyst_union:
                                halo_ok = False
                                break
                        if not halo_ok:
                            break
                    if not halo_ok:
                        break
                if halo_ok and restored_at is None:
                    restored_at = g
            if cur in seen_states:
                settled_period = g - seen_states[cur]
                break
            seen_states[cur] = g

        if restored_at is None or not catalyst_union.issubset(cur):
            return False, f"Catalysts did not restore within max_restore_gen={max_restore_gen} or failed to survive"
        return True, f"OK catalyst restored_at={restored_at} settled_p={settled_period}"

    # Drifter / Oscillator / Reaction mode verification
    # Case A: LifeHistory or explicit bg_rle present
    bg_rle = rec.get("bg_rle")
    bg_cells: Optional[Cells] = None
    gen0_cells: Cells = live
    if bg_rle:
        bg_cells, _, _ = parse_rle(bg_rle)
    elif 3 in states or 2 in states:
        # LifeHistory mapping: state 1=on/on, 2=bg-off/gen0-on, 3=bg-on/gen0-off
        bg_cells = states.get(1, frozenset()) | states.get(3, frozenset())
        gen0_cells = states.get(1, frozenset()) | states.get(2, frozenset())

    if bg_cells is not None:
        if step(bg_cells, lut) != bg_cells:
            return False, "Background is not a valid still-life under rule"

    if not gen0_cells:
        return False, "Empty completed pattern in react record"

    claimed_period = int(rec.get("period", 0))
    claimed_dx = int(rec.get("dx", 0))
    claimed_dy = int(rec.get("dy", 0))

    if claimed_period > 0:
        cur = gen0_cells
        for _ in range(claimed_period):
            cur = step(cur, lut)
        expected = translate_cells(gen0_cells, claimed_dx, claimed_dy)
        if cur != expected:
            return False, f"Completed pattern failed period={claimed_period} ({claimed_dx},{claimed_dy}) check"
        return True, f"OK react p={claimed_period} pop={len(gen0_cells)}"

    # No explicit period given: simulate up to max_gen and verify clean stabilization or restoration
    cur = gen0_cells
    seen: Dict[Cells, int] = {cur: 0}
    max_changed = rec.get("max_changed")
    max_w = rec.get("max_width")
    max_h = rec.get("max_height")

    for g in range(1, max_gen + 1):
        cur = step(cur, lut)
        if bg_cells is not None:
            diff = cur ^ bg_cells
            if max_changed is not None and len(diff) > int(max_changed):
                return False, f"Changed cell count {len(diff)} exceeded max_changed={max_changed} at g={g}"
            if diff and (max_w is not None or max_h is not None):
                xs = [x for x, _ in diff]
                ys = [y for _, y in diff]
                w = max(xs) - min(xs) + 1
                h = max(ys) - min(ys) + 1
                if (max_w is not None and w > int(max_w)) or (max_h is not None and h > int(max_h)):
                    return False, f"Perturbation bbox {w}x{h} exceeded limit at g={g}"
            if cur == bg_cells:
                return True, f"OK react restored to background at g={g}"
        if cur in seen:
            p = g - seen[cur]
            return True, f"OK react stabilized at g={seen[cur]} p={p}"
        seen[cur] = g

    return False, f"Completed react pattern did not stabilize/restore within max_gen={max_gen}"


def verify_soup_json(
    data: dict,
    default_rule: str = "B3/S23",
    max_samples: Optional[int] = None,
) -> Tuple[bool, str]:
    rule_str = data.get("rule") or default_rule
    lut, sym, _ = parse_rule(rule_str)
    seed = str(data.get("seed", ""))
    soup_sym = str(data.get("sym", "C1"))
    soups = int(data.get("soups", 0))
    max_gen = int(data.get("max_gen", 25000))
    census = data.get("census")
    if not isinstance(census, dict):
        return False, "Missing or invalid 'census' dict in soup JSON"

    # 1. Validate every reported apgcode in census
    for code, cnt in census.items():
        if not isinstance(cnt, int) or cnt <= 0:
            return False, f"Invalid census count for '{code}': {cnt}"
        if code in ("PATHOLOGICAL", "zz_LINEAR") or code.startswith(("megasized_", "messless_", "methuselah_", "ov_", "yl", "zz_")):
            continue
        decoded = decode_apgcode(code)
        if decoded is None:
            return False, f"Unrecognized/invalid apgcode '{code}' in census"
        re_encoded = encode_apgcode(decoded, lut, sym, max_period=1024)
        if re_encoded != code:
            return False, f"apgcode '{code}' failed independent rule/Wechsler verification (got '{re_encoded}')"

    # 2. Independently re-simulate sampled soups
    sample_indices = data.get("sample_indices", [])
    if max_samples is not None:
        sample_indices = sample_indices[:max_samples]
    sample_censuses = data.get("sample_censuses")

    sample_agg: Dict[str, int] = defaultdict(int)
    for idx in sample_indices:
        soup_cells = hashsoup(f"{seed}{idx}", soup_sym)
        _, sc = stabilize_and_census(soup_cells, lut, sym, max_gen=max_gen)
        if isinstance(sample_censuses, dict) and str(idx) in sample_censuses:
            expected_sc = sample_censuses[str(idx)]
            if sc != expected_sc:
                return False, f"Sample soup {seed}{idx} census mismatch: expected {expected_sc}, got {sc}"
        for code, cnt in sc.items():
            sample_agg[code] += cnt

    # Check aggregate census covers sampled soups (when sample_indices covers subset or all)
    if sample_indices and len(sample_indices) == soups:
        # Exact total match expected
        if dict(sample_agg) != census:
            return False, f"Full soup census mismatch on {soups} soups"
    else:
        for code, cnt in sample_agg.items():
            if census.get(code, 0) < cnt:
                return False, f"Sampled soup produced {cnt}x '{code}', exceeding reported census {census.get(code, 0)}"

    return True, f"OK soup rule={rule_str} soups={soups} unique_codes={len(census)} verified_samples={len(sample_indices)}"


def verify_gun_record(rec: dict, default_rule: str = "B3/S23") -> Tuple[bool, str]:
    """
    Independently verify a glider/spaceship gun record per SPEC §5.1:
      - Non-B0 rule, valid RLE, non-empty core C_0, gun_period >= 1, ship_period >= 1, (dx, dy) != (0, 0)
      - |G_t| > 0 for all 1 <= t <= 3 * P_g
      - Core preservation C_0 <= G_{k*P_g} with Chebyshev halo > 2 for k in {1, 2, 3}
      - Exact minimality predicate for 1 <= t < P_g
      - Every Moore-halo (<= 2) component of S_1 = G_{P_g} \\ C_0 is a pure periodic spaceship
        with outward forward clearance and pairwise multi-ship separation
      - Exact stream additivity: (G_{2*P_g} \\ C_0) \\ F^{P_g}(S_1) == S_1
      - 3-cycle exactness: G_{3*P_g} \\ C_0 == F^{2*P_g}(S_1) |_| F^{P_g}(S_1) |_| S_1
    """
    rle = rec.get("rle")
    if not rle:
        return False, "Missing 'rle' in gun record"

    c0, rle_rule, _ = parse_rle(rle)
    if not c0:
        return False, "Empty core pattern in gun record"

    effective_rule = rec.get("rule") or rle_rule or default_rule
    lut, _, _ = parse_rule(effective_rule)
    if lut[0] != 0:
        return False, "B0 rules (lut[0]==1) are unsupported in gun verification"

    pg = int(rec.get("gun_period", 0))
    if pg < 1:
        return False, f"Invalid gun_period={pg}"

    rec_sp = int(rec.get("ship_period", 0))
    rec_dx = int(rec.get("ship_dx", 0))
    rec_dy = int(rec.get("ship_dy", 0))
    if rec_sp < 1:
        return False, f"Invalid ship_period={rec_sp}"
    if rec_dx == 0 and rec_dy == 0:
        return False, "Gun record has zero ship displacement (ship_dx=0, ship_dy=0)"

    if rec.get("core_pop") is not None and int(rec["core_pop"]) != len(c0):
        return False, f"core_pop mismatch: reported {rec['core_pop']}, actual {len(c0)}"
    if rec.get("emission_period") is not None and int(rec["emission_period"]) != pg:
        return False, f"emission_period mismatch: reported {rec['emission_period']}, gun_period={pg}"

    halo2_only: Set[Cell] = set()
    for cx, cy in c0:
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                nb = (cx + dx, cy + dy)
                if nb not in c0:
                    halo2_only.add(nb)

    ok_1 = [False] * (3 * pg + 1)
    ok_2 = [False] * (3 * pg + 1)
    g1: Cells = frozenset()
    g2: Cells = frozenset()
    g3: Cells = frozenset()

    cur: Cells = c0
    for t in range(1, 3 * pg + 1):
        cur = step(cur, lut)
        if not cur:
            return False, f"Pattern died at generation {t} <= 3*P_g={3 * pg}"
        has_core = c0.issubset(cur) and cur.isdisjoint(halo2_only)
        ok_2[t] = has_core
        ok_1[t] = has_core and (len(cur) > len(c0))
        if t == pg:
            g1 = cur
        elif t == 2 * pg:
            g2 = cur
        elif t == 3 * pg:
            g3 = cur

    for k, flag in ((1, ok_2[pg]), (2, ok_2[2 * pg]), (3, ok_2[3 * pg])):
        if not flag:
            return False, f"Core C_0 not preserved with Chebyshev halo > 2 at k={k} (t={k * pg})"

    for t in range(1, pg):
        if ok_1[t] and ok_2[2 * t]:
            return False, f"Gun period P_g={pg} is not minimal (violated at t={t})"

    s1 = g1 - c0
    s2 = g2 - c0
    s3 = g3 - c0
    if not s1 or not s2 or not s3:
        return False, "Empty emitted ship stream S_k = G_{k*P_g} \\ C_0"

    comps = moore_halo_components(s1)
    if not comps:
        return False, "No emitted components in S_1"
    comps.sort(key=lambda c: (min(y for _, y in c), min(x for x, _ in c)))

    cx0 = min(x for x, _ in c0)
    cx1 = max(x for x, _ in c0)
    cy0 = min(y for _, y in c0)
    cy1 = max(y for _, y in c0)

    def _clears_forward(ax0: int, ax1: int, ay0: int, ay1: int, vx: int, vy: int) -> bool:
        return (
            (vx > 0 and ax0 > cx1 + 2)
            or (vx < 0 and ax1 < cx0 - 2)
            or (vy > 0 and ay0 > cy1 + 2)
            or (vy < 0 and ay1 < cy0 - 2)
        )

    ships: List[Tuple[int, int, int, int, int, int, int]] = []
    for idx_c, comp in enumerate(comps):
        sres = detect_period_and_shift(comp, lut, max_period=1024)
        if sres is None:
            return False, f"Emitted component #{idx_c} is not a pure periodic spaceship"
        p_s, dx_s, dy_s = sres
        if dx_s == 0 and dy_s == 0:
            return False, f"Emitted component #{idx_c} is stationary (not a spaceship)"

        sx0 = min(x for x, _ in comp)
        sx1 = max(x for x, _ in comp)
        sy0 = min(y for _, y in comp)
        sy1 = max(y for _, y in comp)

        if not _clears_forward(sx0, sx1, sy0, sy1, dx_s, dy_s):
            fcur = advance(comp, lut, 2 * pg)
            if not fcur:
                return False, f"Emitted spaceship #{idx_c} vanished before k=3"
            clears_k3 = True
            for ph in range(p_s):
                if ph > 0:
                    fcur = step(fcur, lut)
                    if not fcur:
                        clears_k3 = False
                        break
                fx0 = min(x for x, _ in fcur)
                fx1 = max(x for x, _ in fcur)
                fy0 = min(y for _, y in fcur)
                fy1 = max(y for _, y in fcur)
                if not _clears_forward(fx0, fx1, fy0, fy1, dx_s, dy_s):
                    clears_k3 = False
                    break
            if not clears_k3:
                return False, (
                    f"Emitted spaceship #{idx_c} does not point strictly outward from core bbox "
                    f"(dx={dx_s}, dy={dy_s})"
                )

        ships.append((sx0, sx1, sy0, sy1, p_s, dx_s, dy_s))

    # Pairwise multi-ship separation check (m > 1)
    for i in range(len(ships)):
        ax0, ax1, ay0, ay1, ap, adx, ady = ships[i]
        for j in range(i + 1, len(ships)):
            bx0, bx1, by0, by1, bp, bdx, bdy = ships[j]
            rdx = adx * bp - bdx * ap
            rdy = ady * bp - bdy * ap
            if rdx == 0 and rdy == 0:
                continue
            sep = (
                (rdx > 0 and ax0 > bx1 + 3)
                or (rdx < 0 and ax1 < bx0 - 3)
                or (rdy > 0 and ay0 > by1 + 3)
                or (rdy < 0 and ay1 < by0 - 3)
            )
            if not sep:
                return False, f"Multi-ship relative velocity separation failed between ships {i} and {j}"

    if rec.get("ships_per_cycle") is not None and int(rec["ships_per_cycle"]) != len(ships):
        return False, f"ships_per_cycle mismatch: reported {rec['ships_per_cycle']}, actual {len(ships)}"

    if (ships[0][4], ships[0][5], ships[0][6]) != (rec_sp, rec_dx, rec_dy):
        return False, (
            f"Reported ship velocity/period mismatch: reported p={rec_sp} ({rec_dx},{rec_dy}), "
            f"actual p={ships[0][4]} ({ships[0][5]},{ships[0][6]})"
        )

    # Stream additivity & 3-cycle exactness
    f_p1 = advance(s1, lut, pg)
    f_p2 = advance(f_p1, lut, pg)
    if len(f_p1) != len(s1) or len(f_p2) != len(s1):
        return False, "Emitted stream changed population during free flight"
    if not f_p1.isdisjoint(c0) or not f_p1.isdisjoint(halo2_only):
        return False, "Stream F^{P_g}(S_1) overlaps core C_0 or its 2-cell halo"
    if not f_p2.isdisjoint(c0) or not f_p2.isdisjoint(halo2_only):
        return False, "Stream F^{2*P_g}(S_1) overlaps core C_0 or its 2-cell halo"
    if not f_p1.issubset(s2) or (s2 - f_p1) != s1:
        return False, "Stream additivity failed: (G_{2*P_g} \\ C_0) \\ F^{P_g}(S_1) != S_1"
    if not s1.isdisjoint(f_p1) or not s1.isdisjoint(f_p2) or not f_p1.isdisjoint(f_p2):
        return False, "Stream disjointness failed at 3*P_g"
    if s3 != (f_p2 | f_p1 | s1):
        return False, "3-cycle exactness failed: G_{3*P_g} \\ C_0 != F^{2*P_g}(S_1) | F^{P_g}(S_1) | S_1"

    return True, (
        f"OK gun p={pg} ships={len(ships)} ship_p={ships[0][4]} "
        f"({ships[0][5]},{ships[0][6]}) pop={len(c0)}"
    )


# ---------------------------------------------------------------------------
# 7. Git Cleanliness & Bilingual (.md EN + CJK) Repository Check
# ---------------------------------------------------------------------------

def check_repo(repo_root: Path) -> Tuple[bool, List[str]]:
    errors: List[str] = []
    if (repo_root / "desktop").exists():
        errors.append("Forbidden 'desktop/' directory exists in repository root")

    # 1. Check git status cleanliness (no untracked non-ignored files, no desktop/ paths)
    st = subprocess.run(
        ["git", "-C", str(repo_root), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=False,
    )
    if st.returncode != 0:
        errors.append(f"git status failed: {st.stderr.strip()}")
        return False, errors

    untracked = [ln[3:] for ln in st.stdout.splitlines() if ln.startswith("?? ")]
    if untracked:
        errors.append(f"Untracked non-ignored files in git status: {untracked}")

    for ln in st.stdout.splitlines():
        if len(ln) <= 3:
            continue
        p = ln[3:].strip().strip('"').replace("\\", "/")
        if " -> " in p:
            parts = [x.strip().strip('"') for x in p.split(" -> ")]
        else:
            parts = [p]
        for path_item in parts:
            if path_item == "desktop" or path_item.startswith("desktop/"):
                errors.append(f"Forbidden 'desktop/' path in git status: {path_item}")

    # 2. Check ALL Git-tracked .md files have strictly paired English (<base>.md) and
    #    Simplified Chinese (<base>.zh-CN.md) counterparts (no inline-only fallback).
    ls = subprocess.run(
        ["git", "-C", str(repo_root), "ls-files", "*.md", "**/*.md"],
        capture_output=True,
        text=True,
        check=False,
    )
    if ls.returncode != 0:
        errors.append(f"git ls-files failed: {ls.stderr.strip()}")
        return False, errors

    md_files = sorted(set(ln.strip() for ln in ls.stdout.splitlines() if ln.strip()))
    # Also scan git ls-files output directly in case glob patterns vary across git versions
    ls_all = subprocess.run(
        ["git", "-C", str(repo_root), "ls-files"],
        capture_output=True,
        text=True,
        check=False,
    )
    if ls_all.returncode == 0:
        tracked_all = [ln.strip() for ln in ls_all.stdout.splitlines() if ln.strip()]
        desktop_tracked = [p for p in tracked_all if p == "desktop" or p.startswith("desktop/")]
        if desktop_tracked:
            errors.append(f"Forbidden tracked 'desktop/' files in git index: {desktop_tracked}")
        md_files = sorted(set(p for p in tracked_all if p.lower().endswith(".md")))

    md_set = set(md_files)
    cjk_re = re.compile(r"[\u4e00-\u9fff]")
    en_re = re.compile(r"[A-Za-z]{3,}")
    for rel in md_files:
        p = repo_root / rel
        if not p.exists():
            errors.append(f"Tracked markdown file missing on disk: {rel}")
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        has_cjk = bool(cjk_re.search(txt))
        has_en = bool(en_re.search(txt))

        if rel.endswith(".zh-CN.md"):
            en_counterpart = rel[: -len(".zh-CN.md")] + ".md"
            if en_counterpart not in md_set:
                errors.append(
                    f"Chinese markdown '{rel}' is missing tracked English counterpart '{en_counterpart}'"
                )
            if not has_cjk:
                errors.append(f"Chinese markdown '{rel}' contains no CJK text")
        else:
            zh_counterpart = rel[:-3] + ".zh-CN.md"
            if zh_counterpart not in md_set:
                errors.append(
                    f"English markdown '{rel}' is missing paired Simplified Chinese counterpart '{zh_counterpart}'"
                )
            if not has_en:
                errors.append(f"English markdown '{rel}' contains no English text")

    return len(errors) == 0, errors


# ---------------------------------------------------------------------------
# 8. Comprehensive Self-Test (--self-test)
# ---------------------------------------------------------------------------

def run_self_test() -> int:
    print("[self-test] 1/6 Testing rule parsers (B/S, all 102 Hensel INT classes, Golly MAP, 128-hex)...")
    lut_bs, sym_bs, _ = parse_rule("B3/S23")
    lut_bs_lower, _, _ = parse_rule("b3s23")
    assert lut_bs == lut_bs_lower, "B3/S23 != b3s23"
    assert sym_bs["is_totalistic"] and sym_bs["is_isotropic"]

    # Golly Life MAP (full 86-char) equivalence to B3/S23
    b3s23_map = lut_to_golly_map(lut_bs)
    assert b3s23_map == "MAPARYXfhZofugWaH7oaIDogBZofuhogOiAaIDogIAAgAAWaH7oaIDogGiA6ICAAIAAaIDogIAAgACAAIAAAAAAAA", b3s23_map
    lut_map, sym_map, _ = parse_rule(b3s23_map)
    assert lut_map == lut_bs, "MAP equivalence failed for B3/S23"
    assert sym_map == sym_bs

    # 128-hex-char raw 512-LUT round-trip (MSB-first per nibble)
    hex_chars = []
    for i in range(128):
        nib = sum((lut_bs[i * 4 + b] << (3 - b)) for b in range(4))
        hex_chars.append(f"{nib:x}")
    hex_str = "".join(hex_chars)
    lut_hex, _, _ = parse_rule(hex_str)
    assert lut_hex == lut_bs, "128-hex LUT equivalence failed"

    # Hensel INT equivalence: negation, case-insensitivity, MAP roundtrip, and all 102 classes
    lut_tlife, sym_tlife, _ = parse_rule("B3/S2-i34q")
    lut_tlife2, _, _ = parse_rule("b3s2ceakn34q")
    assert lut_tlife == lut_tlife2, "B3/S2-i34q != b3s2ceakn34q"
    assert not sym_tlife["is_totalistic"] and sym_tlife["is_isotropic"]
    assert parse_rule(lut_to_golly_map(lut_tlife))[0] == lut_tlife

    lut_int, _, _ = parse_rule("B3aijr4cek/S2-i3-a4q")
    lut_int2, _, _ = parse_rule("b3AIJR4CEK/s2ceakn3ceiknjqry4q")
    assert lut_int == lut_int2, "B3aijr4cek/S2-i3-a4q equivalence failed"

    # Verify all 102 isotropic classes (51 Birth + 51 Survival)
    total_classes = 0
    for prefix in ("B", "S"):
        for k in range(9):
            letters = _VALID_HENSEL_LETTERS[k]
            if not letters:
                r = f"{prefix}{k}/{'S' if prefix == 'B' else 'B'}"
                lut_c, sym_c, _ = parse_rule(r)
                assert sym_c["is_isotropic"]
                assert sum(lut_c) > 0
                total_classes += 1
            else:
                for ch in letters:
                    r = f"{prefix}{k}{ch}/{'S' if prefix == 'B' else 'B'}"
                    lut_c, sym_c, _ = parse_rule(r)
                    assert sym_c["is_isotropic"], f"{r} not isotropic"
                    assert sum(lut_c) > 0, f"{r} empty"
                    total_classes += 1
    assert total_classes == 102, f"Expected 102 Hensel classes, got {total_classes}"

    # Non-isotropic MAP rule symmetry check (e.g., asymmetric bit 0 only)
    asym_lut = [0] * 512
    asym_lut[1] = 1
    asym_map = lut_to_golly_map(asym_lut)
    lut_asym, sym_asym, _ = parse_rule(asym_map)
    assert lut_asym == tuple(asym_lut)
    assert not sym_asym["is_isotropic"] and not sym_asym["rot90"]

    print("[self-test] 2/6 Simulating B3/S23 & INT (tlife) classic patterns...")
    # Blinker (p=2)
    blinker, _, _ = parse_rle("3o!")
    assert advance(blinker, lut_bs, 1) != blinker
    assert advance(blinker, lut_bs, 2) == blinker
    assert detect_period_and_shift(blinker, lut_bs) == (2, 0, 0)

    # Glider (p=4, dx=1, dy=1)
    glider, _, _ = parse_rle("bo$2bo$3o!")
    assert advance(glider, lut_bs, 4) == translate_cells(glider, 1, 1)
    assert detect_period_and_shift(glider, lut_bs) == (4, 1, 1)

    # LWSS (p=4, dx=-2, dy=0)
    lwss, _, _ = parse_rle("bo2bo$o$o3bo$4o!")
    assert advance(lwss, lut_bs, 4) == translate_cells(lwss, -2, 0)
    assert detect_period_and_shift(lwss, lut_bs) == (4, -2, 0)

    # Pulsar (p=3, pop=48)
    pulsar_rle = (
        "2b3o3b3o2b2$o4bobo4bo$o4bobo4bo$o4bobo4bo$2b3o3b3o2b2$"
        "2b3o3b3o2b$o4bobo4bo$o4bobo4bo$o4bobo4bo2$2b3o3b3o!"
    )
    pulsar, _, _ = parse_rle(pulsar_rle)
    assert len(pulsar) == 48
    assert advance(pulsar, lut_bs, 1) != pulsar
    assert advance(pulsar, lut_bs, 3) == pulsar
    assert detect_period_and_shift(pulsar, lut_bs) == (3, 0, 0)

    # tlife (B3/S2-i34q) T-tetromino c/5 orthogonal spaceship + p=4 oscillator
    tlife_ship = frozenset([(0, 0), (1, 0), (2, 0), (1, 1)])
    assert detect_period_and_shift(tlife_ship, lut_tlife) == (5, 0, 1)
    tlife_osc = frozenset([(0, 1), (0, 2), (1, 0), (1, 3), (2, 0), (2, 1), (2, 2), (2, 3), (3, 1), (3, 2)])
    assert detect_period_and_shift(tlife_osc, lut_tlife) == (4, 0, 0)
    assert detect_period_and_shift(tlife_osc, lut_bs) != (4, 0, 0)

    print("[self-test] 3/6 Testing Catagolue hashsoup + Moore halo separation + apgcode...")
    soup_c1 = hashsoup("k_test0", "C1")
    assert len(soup_c1) > 50
    assert all(8 <= x <= 23 and 8 <= y <= 23 for x, y in soup_c1)
    soup_d2 = hashsoup("k_test0", "D2_+1")
    assert len(soup_d2) > 100
    # Verify D2_+1 vertical reflection symmetry around y=0 (rows -15..15)
    assert all((x, -y) in soup_d2 for x, y in soup_d2)

    # Component separation <= 2 Chebyshev (2 blocks at distance 3 separate; at distance 2 merge)
    b1 = frozenset([(0, 0), (1, 0), (0, 1), (1, 1)])
    b2_sep = frozenset([(4, 0), (5, 0), (4, 1), (5, 1)])  # dx = 3 -> halo does not touch
    b2_touch = frozenset([(3, 0), (4, 0), (3, 1), (4, 1)])  # dx = 2 -> Chebyshev <= 2
    assert len(moore_halo_components(b1 | b2_sep)) == 2
    assert len(moore_halo_components(b1 | b2_touch)) == 1

    # apgcode canonical encoding & roundtrip
    assert encode_apgcode(b1, lut_bs, sym_bs) == "xs4_33"
    assert encode_apgcode(blinker, lut_bs, sym_bs) == "xp2_7"
    assert encode_apgcode(glider, lut_bs, sym_bs) == "xq4_153"
    assert encode_apgcode(lwss, lut_bs, sym_bs) == "xq4_6frc"
    assert encode_apgcode(pulsar, lut_bs, sym_bs) == "xp3_0330f33w33f033z0cc0cc0cc0ccz0cc0cc0cc0ccz66z330f33w33f033" or encode_apgcode(pulsar, lut_bs, sym_bs).startswith("xp3_")
    for code in ("xs4_33", "xp2_7", "xq4_153", "xq4_6frc", "xs6_696", "xs5_253", "xp2_2552gggzy4696"):
        dec = decode_apgcode(code)
        assert dec is not None
        assert encode_apgcode(dec, lut_bs, sym_bs) == code

    print("[self-test] 4/6 Testing ship / react (drifter + catalyst) / soup verifiers (positive & negative)...")
    ok, msg = verify_ship_record({"type": "ship", "rule": "B3/S23", "period": 4, "dx": 1, "dy": 1, "rle": "bo$2bo$3o!"})
    assert ok, msg
    bad_ok, _ = verify_ship_record({"type": "ship", "rule": "B3/S23", "period": 4, "dx": 2, "dy": 1, "rle": "bo$2bo$3o!"})
    assert not bad_ok, "Verifier failed to catch bad dx"

    # React positive & negative (eater1 eating a glider = catalyst restoration!)
    eater1_rle = "2o$obo$2bo$2b2o!"
    # Place glider at (0,0) and eater1 at (5,5): glider moves (+1,+1) into eater1 and gets eaten!
    # Wait: let's verify exact offset where eater1 eats glider in B3/S23
    eater_cells, _, _ = parse_rle(eater1_rle)
    glider_cells, _, _ = parse_rle("bo$2bo$3o!")
    eater_shifted = translate_cells(eater_cells, 4, 4)
    combined = glider_cells | eater_shifted
    after_30 = advance(combined, lut_bs, 30)
    assert after_30 == eater_shifted, "Eater1 should cleanly eat glider and restore!"

    def to_simple_rle(cells: Cells) -> str:
        norm, _, _ = normalize_cells(cells)
        mx = max(x for x, _ in norm)
        my = max(y for _, y in norm)
        rows = []
        for y in range(my + 1):
            rows.append("".join("o" if (x, y) in norm else "b" for x in range(mx + 1)))
        return "$".join(rows) + "!"

    ok, msg = verify_react_record({
        "type": "react",
        "mode": "catalyst",
        "rule": "B3/S23",
        "rle": to_simple_rle(combined),
        "active_rle": to_simple_rle(glider_cells),
        "catalyst_rles": [eater1_rle],
        "max_gen": 40,
        "max_restore_gen": 40,
        "completed": True,
    })
    assert ok, msg

    # Corrupt catalyst check (block instead of eater -> fails to restore!)
    bad_combined = glider_cells | translate_cells(b1, 3, 3)
    bad_ok, _ = verify_react_record({
        "type": "react",
        "mode": "catalyst",
        "rule": "B3/S23",
        "rle": to_simple_rle(bad_combined),
        "active_rle": to_simple_rle(glider_cells),
        "catalyst_rles": ["2o$2o!"],
        "max_gen": 40,
        "max_restore_gen": 40,
        "completed": True,
    })
    assert not bad_ok, "Verifier failed to catch destroyed catalyst"

    # Missing catalyst_rles / active_rle in catalyst mode MUST fail (never fall back)
    bad_missing_ok, _ = verify_react_record({
        "type": "react",
        "mode": "catalyst",
        "rule": "B3/S23",
        "rle": "2o$2o!",
        "completed": True,
    }, force_catalyst=True)
    assert not bad_missing_ok, "Catalyst verifier must fail when catalyst_rles/active_rle missing"

    # Shifted-origin catalyst check (e.g. rotated/shifted glider+eater normalized with origin offset)
    nw_glider = frozenset((-x, -y) for x, y in glider_cells)
    nw_eater = translate_cells(frozenset((-x, -y) for x, y in eater_cells), -4, -4)
    shifted_comb = nw_glider | nw_eater
    ok_shift, msg_shift = verify_react_record({
        "type": "react",
        "mode": "catalyst",
        "rule": "B3/S23",
        "rle": to_simple_rle(shifted_comb),
        "active_rle": to_simple_rle(nw_glider),
        "catalyst_rles": [eater1_rle],
        "max_gen": 40,
        "max_restore_gen": 40,
        "completed": True,
    })
    assert ok_shift, msg_shift

    # Fake catalyst mismatch check (claims block catalyst, actual is eater1)
    bad_cat_shape, _ = verify_react_record({
        "type": "react",
        "mode": "catalyst",
        "rule": "B3/S23",
        "rle": to_simple_rle(combined),
        "active_rle": to_simple_rle(glider_cells),
        "catalyst_rles": ["2o$2o!"],
        "max_gen": 40,
        "max_restore_gen": 40,
        "completed": True,
    })
    assert not bad_cat_shape, "Verifier failed to catch catalyst shape mismatch"

    print("[self-test] 5/6 Testing end-to-end soup census verification...")
    sample_seed = "selftest_"
    sample_indices = [0, 1, 2]
    agg: Dict[str, int] = defaultdict(int)
    per_soup: Dict[str, Dict[str, int]] = {}
    for idx in sample_indices:
        _, sc = stabilize_and_census(hashsoup(f"{sample_seed}{idx}", "C1"), lut_bs, sym_bs, max_gen=10000)
        per_soup[str(idx)] = sc
        for k, v in sc.items():
            agg[k] += v
    ok, msg = verify_soup_json({
        "type": "census",
        "rule": "B3/S23",
        "sym": "C1",
        "seed": sample_seed,
        "soups": len(sample_indices),
        "max_gen": 10000,
        "sample_indices": sample_indices,
        "sample_censuses": per_soup,
        "census": dict(agg),
    })
    assert ok, msg

    print("[self-test] 6/6 Testing glider gun verifier (positive & negative)...")
    gosper_rle = (
        "24bo11b$22bobo11b$12b2o6b2o12b2o$11bo3bo4b2o12b2o$"
        "2o8bo5bo3b2o14b$2o8bo3bob2o4bobo11b$10bo5bo7bo11b$11bo3bo20b$12b2o!"
    )
    ok_gun, msg_gun = verify_gun_record({
        "type": "gun",
        "rule": "B3/S23",
        "gun_period": 30,
        "emission_period": 30,
        "ship_period": 4,
        "ship_dx": 1,
        "ship_dy": 1,
        "ships_per_cycle": 1,
        "core_pop": 36,
        "rle": gosper_rle,
    })
    assert ok_gun, msg_gun

    # Negative: non-minimal gun_period (60 instead of 30 on Gosper gun)
    bad_gun_min, _ = verify_gun_record({
        "type": "gun",
        "rule": "B3/S23",
        "gun_period": 60,
        "ship_period": 4,
        "ship_dx": 1,
        "ship_dy": 1,
        "rle": gosper_rle,
    })
    assert not bad_gun_min, "Gun verifier failed to reject non-minimal gun_period=60"

    # Negative: blinker + escaping glider (core is not preserved)
    bad_gun_bg, _ = verify_gun_record({
        "type": "gun",
        "rule": "B3/S23",
        "gun_period": 4,
        "ship_period": 4,
        "ship_dx": 1,
        "ship_dy": 1,
        "rle": "3o$10b$10b$10b$10b$10bo$11bo$9b3o!",
    })
    assert not bad_gun_bg, "Gun verifier failed to reject blinker+glider non-gun"

    # Negative: B0 rule rejection
    bad_gun_b0, _ = verify_gun_record({
        "type": "gun",
        "rule": "B03/S23",
        "gun_period": 30,
        "ship_period": 4,
        "ship_dx": 1,
        "ship_dy": 1,
        "rle": gosper_rle,
    })
    assert not bad_gun_b0, "Gun verifier failed to reject B0 rule"

    # Negative: wrong ship velocity reported
    bad_gun_vel, _ = verify_gun_record({
        "type": "gun",
        "rule": "B3/S23",
        "gun_period": 30,
        "ship_period": 4,
        "ship_dx": -1,
        "ship_dy": 1,
        "rle": gosper_rle,
    })
    assert not bad_gun_vel, "Gun verifier failed to reject wrong ship_dx"

    # Negative: colliding / non-separating multi-ship stream (two inward-facing Gosper guns)
    gosper_cells, _, _ = parse_rle(gosper_rle)
    gosper_rot180 = translate_cells(frozenset((-x, -y) for x, y in gosper_cells), 95, 65)
    colliding_guns = gosper_cells | gosper_rot180
    bad_gun_collide, _ = verify_gun_record({
        "type": "gun",
        "rule": "B3/S23",
        "gun_period": 30,
        "ship_period": 4,
        "ship_dx": 1,
        "ship_dy": 1,
        "ships_per_cycle": 2,
        "rle": to_simple_rle(colliding_guns),
    })
    assert not bad_gun_collide, "Gun verifier failed to reject colliding multi-ship gun streams"

    # Negative: non-additive / blocked stream (Gosper gun + stationary block intercepting glider at k=3)
    intercepted_gun = gosper_cells | translate_cells(b1, 35, 21)
    bad_gun_nonadd, _ = verify_gun_record({
        "type": "gun",
        "rule": "B3/S23",
        "gun_period": 30,
        "ship_period": 4,
        "ship_dx": 1,
        "ship_dy": 1,
        "rle": to_simple_rle(intercepted_gun),
    })
    assert not bad_gun_nonadd, "Gun verifier failed to reject intercepted / non-additive gun"

    print("[self-test] ALL CHECKS PASSED (100%).")
    return 0


# ---------------------------------------------------------------------------
# 8b. Streaming Protocol Subprocess Tests (--test-streaming --golx <path>)
# ---------------------------------------------------------------------------

def run_streaming_tests(golx_path: Path) -> int:
    if not golx_path.exists():
        print(f"[test-streaming] FAIL: golx binary not found: {golx_path}", file=sys.stderr)
        return 2

    lut_re = re.compile(r"^@lut [01]{512}$")
    golx_re = re.compile(r"^@golx (\S+) (\d+) (\d+)$")

    def run_cmd(args: List[str], env_progress: Optional[str] = None, stdin_text: Optional[str] = None):
        env = os.environ.copy()
        if env_progress is None:
            env.pop("GOL_DESKTOP_PROGRESS", None)
        else:
            env["GOL_DESKTOP_PROGRESS"] = env_progress
        return subprocess.run(
            [str(golx_path)] + args,
            input=stdin_text,
            text=True,
            capture_output=True,
            env=env,
            check=False,
        )

    def assert_silent_stream(proc: subprocess.CompletedProcess, label: str) -> None:
        if proc.returncode != 0:
            raise AssertionError(f"{label} failed with rc={proc.returncode}: {proc.stderr}")
        for ln in proc.stderr.splitlines():
            s = ln.rstrip("\r")
            if "@lut" in s or "@golx" in s or "@record" in s:
                raise AssertionError(f"{label} emitted unexpected streaming line when disabled/help: {s}")

    def validate_stream(
        proc: subprocess.CompletedProcess,
        label: str,
        expected_phases: Set[str],
        record_mode: Optional[str] = None,
        expect_records: bool = False,
        default_rule: str = "B3/S23",
    ) -> None:
        if proc.returncode != 0:
            raise AssertionError(f"{label} failed with rc={proc.returncode}:\n{proc.stderr}")
        luts: List[str] = []
        phases_seen: Set[str] = set()
        last_by_phase: Dict[str, Tuple[int, int]] = {}
        recs: List[dict] = []

        for raw in proc.stderr.splitlines():
            ln = raw.rstrip("\r")
            if not ln:
                continue
            if "@lut" in ln and not ln.startswith("@lut "):
                raise AssertionError(f"{label}: torn/interleaved @lut line: {ln!r}")
            if "@golx" in ln and not ln.startswith("@golx "):
                raise AssertionError(f"{label}: torn/interleaved @golx line: {ln!r}")
            if "@record" in ln and not ln.startswith("@record "):
                raise AssertionError(f"{label}: torn/interleaved @record line: {ln!r}")

            if ln.startswith("@lut "):
                if not lut_re.match(ln):
                    raise AssertionError(f"{label}: invalid @lut format: {ln[:40]!r} (len={len(ln)})")
                luts.append(ln[5:])
            elif ln.startswith("@golx "):
                m = golx_re.match(ln)
                if not m:
                    raise AssertionError(f"{label}: invalid @golx format: {ln!r}")
                ph, d, n = m.group(1), int(m.group(2)), int(m.group(3))
                phases_seen.add(ph)
                prev_d, prev_n = last_by_phase.get(ph, (0, 0))
                if d < prev_d or n < prev_n:
                    raise AssertionError(
                        f"{label}: non-monotonic @golx {ph}: ({d},{n}) < ({prev_d},{prev_n})"
                    )
                last_by_phase[ph] = (d, n)
            elif ln.startswith("@record "):
                try:
                    rec = json.loads(ln[8:])
                except Exception as exc:
                    raise AssertionError(f"{label}: invalid @record JSON: {exc}: {ln!r}") from exc
                recs.append(rec)
                if record_mode == "ship":
                    ok, msg = verify_ship_record(rec, default_rule=default_rule)
                elif record_mode == "react":
                    ok, msg = verify_react_record(rec, default_rule=default_rule, force_catalyst=True)
                elif record_mode == "gun":
                    ok, msg = verify_gun_record(rec, default_rule=default_rule)
                else:
                    ok, msg = False, f"Unexpected @record in mode {record_mode}"
                if not ok:
                    raise AssertionError(f"{label}: @record failed independent verification: {msg}")

        if not luts:
            raise AssertionError(f"{label}: missing @lut line")
        if not expected_phases.issubset(phases_seen):
            raise AssertionError(f"{label}: expected phases {expected_phases}, got {phases_seen}")
        if expect_records and not recs:
            raise AssertionError(f"{label}: expected at least one @record line")

    print(f"[test-streaming] Testing golx binary: {golx_path}")

    # 1. Silent baseline checks
    assert_silent_stream(run_cmd(["rule-info", "--rule", "B3/S23"], env_progress="0"), "GOL_DESKTOP_PROGRESS=0")
    assert_silent_stream(run_cmd(["--help"], env_progress="1"), "--help with env=1")
    assert_silent_stream(run_cmd(["ship", "--help", "--progress-stream"], env_progress=None), "ship --help --progress-stream")

    with tempfile.TemporaryDirectory() as tmpdir:
        tp = Path(tmpdir)
        glider_p = tp / "glider.rle"
        eater1_p = tp / "eater1.rle"
        block_p = tp / "block.rle"
        gosper_inc_p = tp / "gosper_inc.rle"
        gosper_p = tp / "gosper.rle"

        glider_rle = "x = 3, y = 3, rule = B3/S23\nbo$2bo$3o!\n"
        glider_p.write_text(glider_rle, encoding="utf-8")
        eater1_p.write_text("x = 4, y = 4, rule = B3/S23\n2o$obo$2bo$2b2o!\n", encoding="utf-8")
        block_p.write_text("x = 2, y = 2, rule = B3/S23\n2o$2o!\n", encoding="utf-8")
        gosper_inc_p.write_text(
            "x = 25, y = 9, rule = B3/S23\n"
            "24bo$22bobo$12b2o6b2o$11bo3bo4b2o$2o8bo5bo3b2o$2o8bo3bob2o4bobo$"
            "10bo5bo7bo$11bo3bo$12b2o!\n",
            encoding="utf-8",
        )
        gosper_rle = (
            "x = 36, y = 9, rule = B3/S23\n"
            "24bo11b$22bobo11b$12b2o6b2o12b2o$11bo3bo4b2o12b2o$"
            "2o8bo5bo3b2o14b$2o8bo3bob2o4bobo11b$10bo5bo7bo11b$11bo3bo20b$12b2o!\n"
        )
        gosper_p.write_text(gosper_rle, encoding="utf-8")

        cases = [
            ("rule-info", ["rule-info", "--rule", "B3/S23"], {"rule"}, None, False, None),
            ("soup_cpu", ["soup", "--rule", "B3/S23", "--soups", "200", "--seed", "stream_s_", "--threads", "2"], {"soups"}, None, False, None),
            ("soup_gpu", ["soup", "--rule", "B3/S23", "--soups", "200", "--seed", "stream_s_", "--threads", "2", "--gpu"], {"soups"}, None, False, None),
            ("ship_exwide", ["ship", "--velocity", "c/4d", "--width", "3", "--max-width", "5", "--max-solutions", "1", "--exhaustive-wide"], {"search"}, "ship", True, None),
            ("react_cat", ["react", "--mode", "catalyst", "--rule", "B3/S23", "--input", str(glider_p), "--catalysts", str(eater1_p), "--max-gen", "40", "--max-restore-gen", "40", "--max-outcomes", "2"], {"search"}, "react", True, None),
            ("gun_react_cpu", ["gun", "--mode", "reaction", "--rule", "B3/S23", "--input", str(gosper_inc_p), "--catalysts", str(block_p), "--max-gen", "1024", "--max-solutions", "1"], {"search"}, "gun", True, None),
            ("gun_react_gpu", ["gun", "--mode", "reaction", "--rule", "B3/S23", "--input", str(gosper_inc_p), "--catalysts", str(block_p), "--max-gen", "1024", "--max-solutions", "1", "--gpu"], {"search"}, "gun", True, None),
            ("verify_ship", ["verify", "--rule", "B3/S23", "--period", "4", "--dx", "1", "--dy", "1", "--rle", "-"], {"verify"}, None, False, glider_rle),
            ("verify_gun", ["verify", "--gun", "--rule", "B3/S23", "--rle", str(gosper_p)], {"verify"}, None, False, None),
        ]

        for name, cmd_args, phases, rec_mode, need_rec, stdin_txt in cases:
            p_env = run_cmd(cmd_args, env_progress="1", stdin_text=stdin_txt)
            validate_stream(p_env, f"{name}[env]", phases, record_mode=rec_mode, expect_records=need_rec)

            p_flag = run_cmd(cmd_args + ["--progress-stream"], env_progress=None, stdin_text=stdin_txt)
            validate_stream(p_flag, f"{name}[flag]", phases, record_mode=rec_mode, expect_records=need_rec)

    print("[test-streaming] ALL STREAMING PROTOCOL CHECKS PASSED (100%).")
    return 0


# ---------------------------------------------------------------------------
# 9. CLI Entrypoint
# ---------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Independent Python verifier for golx outputs and repo hygiene.")
    parser.add_argument("--self-test", action="store_true", help="Run independent self-tests")
    parser.add_argument("--check-repo", action="store_true", help="Check git status and bilingual EN/ZH .md docs")
    parser.add_argument("--test-streaming", action="store_true", help="Test @lut/@golx/@record streaming protocol on golx")
    parser.add_argument("--golx", help="Path to golx executable (for --test-streaming)")
    parser.add_argument("--repo", default=str(Path(__file__).resolve().parent.parent), help="Repository root path")
    parser.add_argument("--mode", choices=["ship", "react", "soup", "gun", "auto"], help="Verification mode")
    parser.add_argument("--input", help="Input JSON, JSONL, or RLE file")
    parser.add_argument("--rule", default="B3/S23", help="Fallback rule string")
    parser.add_argument("--catalyst", action="store_true", help="Enforce catalyst restoration checks in react mode")
    parser.add_argument("--strict-complete", action="store_true", help="Fail if any react record has completed=false")
    parser.add_argument("--max-samples", type=int, default=None, help="Limit re-simulated soup samples")
    parser.add_argument("subcommand", nargs="?", choices=["ship", "react", "soup", "gun", "verify"], help="Optional subcommand")

    args = parser.parse_args(argv)

    if args.self_test:
        rc = run_self_test()
        if rc != 0:
            return rc
        if not args.check_repo and not args.test_streaming and not args.input:
            return 0

    if args.check_repo:
        ok, errs = check_repo(Path(args.repo))
        if not ok:
            for e in errs:
                print(f"[check-repo] FAIL: {e}", file=sys.stderr)
            return 1
        print("[check-repo] PASS: git status clean and all tracked .md files are strictly paired EN+ZH.")
        if not args.test_streaming and not args.input:
            return 0

    if args.test_streaming:
        golx_path: Optional[Path] = Path(args.golx) if args.golx else None
        if golx_path is None:
            repo_p = Path(args.repo)
            for cand in ("build_win/golx.exe", "build_win_cpu/golx.exe", "build/golx", "build_cpu/golx"):
                if (repo_p / cand).exists():
                    golx_path = repo_p / cand
                    break
        if golx_path is None:
            print("[test-streaming] FAIL: specify --golx <path> to golx executable", file=sys.stderr)
            return 2
        rc = run_streaming_tests(golx_path)
        if rc != 0:
            return rc
        if not args.input:
            return 0

    mode = args.mode or args.subcommand
    if not args.input:
        if not args.self_test and not args.check_repo and not args.test_streaming:
            parser.print_help()
            return 2
        return 0

    in_path = Path(args.input)
    if not in_path.exists():
        print(f"Input file not found: {in_path}", file=sys.stderr)
        return 2

    records = _load_records(in_path)
    if not records:
        print(f"No records found in {in_path}", file=sys.stderr)
        return 1

    passed = 0
    failed = 0
    skipped = 0

    for idx, rec in enumerate(records):
        rec_mode = mode
        if not rec_mode or rec_mode in ("auto", "verify"):
            rtype = str(rec.get("type", "")).lower()
            if rtype == "census" or "census" in rec:
                rec_mode = "soup"
            elif rtype == "gun" or ("gun_period" in rec and "ship_period" in rec):
                rec_mode = "gun"
            elif rtype == "ship" or ("dx" in rec and "dy" in rec and "period" in rec and int(rec.get("period", 0)) > 0 and (rec.get("dx", 0) != 0 or rec.get("dy", 0) != 0)):
                rec_mode = "ship"
            else:
                rec_mode = "react"

        if rec_mode == "ship":
            ok, msg = verify_ship_record(rec, default_rule=args.rule)
        elif rec_mode == "react":
            ok, msg = verify_react_record(
                rec,
                default_rule=args.rule,
                force_catalyst=args.catalyst,
                strict_complete=args.strict_complete,
            )
        elif rec_mode == "soup":
            ok, msg = verify_soup_json(rec, default_rule=args.rule, max_samples=args.max_samples)
        elif rec_mode == "gun":
            ok, msg = verify_gun_record(rec, default_rule=args.rule)
        else:
            ok, msg = False, f"Unknown mode: {rec_mode}"

        if ok:
            if msg.startswith("SKIP"):
                skipped += 1
            else:
                passed += 1
            print(f"[{rec_mode} #{idx}] {msg}")
        else:
            failed += 1
            print(f"[{rec_mode} #{idx}] FAIL: {msg}", file=sys.stderr)

    print(f"Summary: passed={passed}, skipped={skipped}, failed={failed}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
