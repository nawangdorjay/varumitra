"""Shared HTTP + provenance helpers for all collectors.

Every downloaded artifact gets a sidecar manifest (JSON) recording the
source URL, license, fetch timestamp, byte size and SHA-256 - so the
dataset can be audited and re-hydrated deterministically later.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import pathlib
import time

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def new_session(total_retries: int = 4, backoff: float = 1.5) -> requests.Session:
    """Session with connection-pooling and exponential-backoff retries."""
    session = requests.Session()
    retry = Retry(
        total=total_retries, connect=total_retries, read=total_retries,
        backoff_factor=backoff, status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET", "POST"),
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=8, pool_maxsize=8)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": "VaruMitra/1.0 (SIC AI capstone; contact: student project)"})
    return session


def get_json(session: requests.Session, url: str, params: dict | None = None,
             method: str = "GET", json_body: dict | None = None,
             timeout: int = 90) -> dict:
    resp = session.request(method, url, params=params, json=json_body, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def download(session: requests.Session, url: str, dest: pathlib.Path,
             timeout: int = 180) -> pathlib.Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with session.get(url, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        with open(dest, "wb") as fh:
            for chunk in resp.iter_content(chunk_size=1 << 16):
                fh.write(chunk)
    return dest


def sha256_file(path: pathlib.Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def write_manifest(path: pathlib.Path, **meta) -> pathlib.Path:
    """Sidecar provenance manifest next to a data file (`.manifest.json`)."""
    manifest = {"fetched_at": now_iso(), **meta}
    sidecar = path.with_suffix(path.suffix + ".manifest.json")
    sidecar.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return sidecar


def rate_limit_guard(pause_s: float) -> None:
    time.sleep(pause_s)
