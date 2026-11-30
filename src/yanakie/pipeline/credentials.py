"""Credential gates for the steps that genuinely need live accounts."""

from __future__ import annotations

import os
from pathlib import Path


class CredentialsRequired(RuntimeError):
    """Raised instead of attempting a live step without credentials. Never fabricate results."""


def cdse_available(env: dict[str, str] | None = None) -> bool:
    """True if non-interactive CDSE client credentials are present in the environment."""
    env = os.environ if env is None else env
    return bool(env.get("CDSE_CLIENT_ID") and env.get("CDSE_CLIENT_SECRET"))


def cds_available(env: dict[str, str] | None = None, home: Path | None = None) -> bool:
    """True if ERA5/CDS API credentials exist (``CDSAPI_KEY`` or ``~/.cdsapirc``)."""
    env = os.environ if env is None else env
    rc = (home or Path.home()) / ".cdsapirc"
    return bool(env.get("CDSAPI_KEY")) or rc.is_file()


def require_cdse(env: dict[str, str] | None = None) -> None:
    """Fail with instructions unless CDSE openEO credentials are available."""
    if not cdse_available(env):
        raise CredentialsRequired(
            "CDSE (openEO) credentials missing: register at dataspace.copernicus.eu, create an "
            "OIDC client, and export CDSE_CLIENT_ID and CDSE_CLIENT_SECRET. "
            "No live step was attempted and no result was produced."
        )


def require_cds(env: dict[str, str] | None = None, home: Path | None = None) -> None:
    """Fail with instructions unless ERA5 (CDS) credentials are available."""
    if not cds_available(env, home):
        raise CredentialsRequired(
            "ERA5/CDS credentials missing: create an ECMWF/CDS account, accept the ERA5 licence, "
            "and put url/key in ~/.cdsapirc (or set CDSAPI_KEY). pyaps3 cannot run without it."
        )
