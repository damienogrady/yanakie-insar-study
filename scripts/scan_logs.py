"""Scan logs and ledgers for presigned URLs, tokens or credential values (exit 1 if found)."""

import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = [
    re.compile(r"https?://\S*(X-Amz-|Signature=|access_token|token=)", re.I),
    re.compile(r"Bearer\s+[A-Za-z0-9._-]{20,}"),
    re.compile(r"eyJ[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{20,}"),
    re.compile(r"https?://[^\s\"']+\.(tif|tiff)\b", re.I),
]
ENV = ["CDSE_CLIENT_SECRET", "CDSE_S3_SECRET_KEY", "CDSAPI_KEY"]


def main() -> int:
    """Return 1 if any scanned file contains a suspect pattern or a secret value."""
    secrets = [os.environ[k] for k in ENV if len(os.environ.get(k, "")) >= 8]
    files = [*ROOT.glob("runs/*.log"), *ROOT.glob("data/ledger/*.json")]
    bad = 0
    for f in files:
        text = f.read_text(errors="replace")
        for i, pat in enumerate(PATTERNS):
            if pat.search(text):
                print(f"{f.relative_to(ROOT)}: suspect pattern #{i}")
                bad = 1
        if any(sec in text for sec in secrets):
            print(f"{f.relative_to(ROOT)}: contains a credential value")
            bad = 1
    print("scan clean" if not bad else "SCAN FAILED")
    return bad


if __name__ == "__main__":
    sys.exit(main())
