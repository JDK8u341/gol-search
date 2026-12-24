"""Compare every predicted Stage-A fleet against the per-index V3 CPU census.
Usage: check.py fleet-codes.txt full-census.json; generate the latter with
golx soup --backend cpu --sample-count <soups> ... identical options and seed.
Neither CPU profiling nor this check is a T4 benchmark."""
from collections import Counter
from pathlib import Path
import json, sys
rows=Path(sys.argv[1]).read_text().splitlines()
reference=json.loads(Path(sys.argv[2]).read_bytes())['sample_censuses']
for row in rows:
    idx,*codes=row.split()
    assert dict(Counter(codes))==reference[idx],(idx,Counter(codes),reference[idx])
print(f'All {len(rows)} independently predicted terminal soups match every per-seed APG/count.')
