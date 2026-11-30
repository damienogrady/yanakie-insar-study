"""Per-pair robustness test for desc c0 and asc-s1b c0 (same method as c1_unwrap_test.py).

Usage: c0_asc_unwrap_test.py V2_ROOT OUT_DIR
Runs scripts/c1_unwrap_test.py on each target, then merges the two JSONs into
OUT_DIR/c0_asc_unwrap_test.json. Read-only on V2_ROOT; zero PU.
"""

import json
import subprocess
import sys
from pathlib import Path

V, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
HERE = Path(__file__).parent
TARGETS = {
    "desc_c0": (
        "fullpass/desc_o45_merged/yanakie-desc-o45",
        "comp0",
        "desc_o45_merged__yanakie-desc-o45__comp0",
    ),
    "asc_s1b_c0": (
        "fullpass/dual_2019_2021/yanakie-asc-o126-s1b",
        "comp0",
        "dual_2019_2021__yanakie-asc-o126-s1b__comp0",
    ),
}
merged = {"provenance": "scripts/c0_asc_unwrap_test.py -> scripts/c1_unwrap_test.py"}
for tag, (fp, comp, s6) in TARGETS.items():
    subprocess.run(
        [sys.executable, str(HERE / "c1_unwrap_test.py"), str(V), str(OUT), fp, comp, s6, tag],
        check=True,
    )
    merged[tag] = json.loads((OUT / f"{tag}.json").read_text())
(OUT / "c0_asc_unwrap_test.json").write_text(json.dumps(merged, indent=1))
