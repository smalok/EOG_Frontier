"""Offline public dataset downloader for EOG Frontier training pipelines.

Uses Python stdlib ``urllib.request`` only (no third-party download deps).
Downloads compact subsets into ``data/raw/`` (gitignored) with disk-space
guardrails, streaming ``.part`` writes, atomic rename, size-matched skipping,
and retry with exponential backoff.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

OPENNEURO_S3_BASE = "https://s3.amazonaws.com/openneuro.org"
FIGSHARE_ARTICLE_API = "https://api.figshare.com/v2/articles/24485689"
USER_AGENT = "eog-frontier-offline-downloader/1.0"
CHUNK_BYTES = 1024 * 1024  # 1 MiB
MAX_RETRIES = 3
RETRY_BACKOFF_BASE_S = 2.0

COMPACT_DATASETS: tuple[str, ...] = (
    "ds007338",
    "ds004348_wake",
    "ds006036",
    "ds007526_rest",
    "eeget_als",
)

ALL_DATASET_CHOICES: tuple[str, ...] = (*COMPACT_DATASETS, "all_compact")

SKIPPED_HUGE_DATASETS: dict[str, str] = {
    "ds004348": "Full overnight PSG dataset is ~12.6 GB; use ds004348_wake subset instead.",
    "ds005178": "EESM23 ear-EEG sleep PSG is ~90.7 GB (exceeds compact local disk budget).",
    "ds008302": "Cognitive Overload & Rest is ~206.9 GB (exceeds compact local disk budget).",
    "ds007020": "PD EEG Mortality Dataset has no healthy control (HC) group.",
    "ucl_figshare_als": "ALS-only cohort (no healthy control group for binary classification).",
}

_DS006036_ROOT_FILES = frozenset(
    {"dataset_description.json", "participants.tsv", "participants.json"}
)
_DS006036_EEG_SUFFIXES = (".set", ".fdt", "_channels.tsv", "_eeg.json", "_events.tsv")
_DS007526_ROOT_FILES = frozenset(
    {"dataset_description.json", "participants.tsv", "participants.json"}
)
_DS004348_META_NAMES = frozenset({"dataset_description.json", "participants.tsv"})
_SUB_EEG_RE = re.compile(r"^sub-[^/]+/eeg/")


@dataclass(frozen=True, slots=True)
class PlannedFile:
    """A single remote file queued for download."""

    dataset: str
    url: str
    rel_path: str
    size_bytes: int


@dataclass(frozen=True, slots=True)
class DatasetDownloadSummary:
    """Download statistics for one dataset."""

    dataset: str
    planned_files: int
    downloaded_files: int
    skipped_files: int
    downloaded_bytes: int
    skipped_bytes: int
    elapsed_seconds: float
    dry_run: bool


def _format_mb(num_bytes: int) -> str:
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def _format_gb(num_bytes: int) -> str:
    return f"{num_bytes / (1024**3):.2f} GB"


def _strip_ns(tag: str) -> str:
    if "}" in tag:
        return tag.split("}", 1)[1]
    return tag


def _http_get_bytes(url: str, timeout: float = 60.0) -> bytes:
    """GET ``url`` and return response body with retries on transient errors."""
    last_err: Exception | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
            if isinstance(exc, urllib.error.HTTPError) and 400 <= exc.code < 500 and exc.code != 429:
                raise
            if attempt < MAX_RETRIES:
                wait_s = RETRY_BACKOFF_BASE_S**attempt
                print(
                    f"  [retry {attempt}/{MAX_RETRIES}] GET failed ({exc}); sleeping {wait_s:.1f}s",
                    file=sys.stderr,
                )
                time.sleep(wait_s)
    assert last_err is not None
    raise last_err


def list_openneuro_s3(prefix: str) -> list[tuple[str, int]]:
    """List all ``(key, size_bytes)`` entries under an OpenNeuro S3 prefix (handles pagination)."""
    entries: list[tuple[str, int]] = []
    continuation_token: str | None = None

    while True:
        params: dict[str, str] = {"list-type": "2", "prefix": prefix}
        if continuation_token is not None:
            params["continuation-token"] = continuation_token
        query = urllib.parse.urlencode(params, quote_via=urllib.parse.quote)
        url = f"{OPENNEURO_S3_BASE}/?{query}"
        xml_bytes = _http_get_bytes(url)
        root = ET.fromstring(xml_bytes)

        is_truncated = False
        next_token: str | None = None

        for child in root:
            tag = _strip_ns(child.tag)
            if tag == "Contents":
                key: str | None = None
                size_bytes = 0
                for item in child:
                    item_tag = _strip_ns(item.tag)
                    if item_tag == "Key" and item.text:
                        key = item.text
                    elif item_tag == "Size" and item.text:
                        size_bytes = int(item.text)
                if key is not None and not key.endswith("/"):
                    entries.append((key, size_bytes))
            elif tag == "IsTruncated" and child.text:
                is_truncated = child.text.strip().lower() == "true"
            elif tag == "NextContinuationToken" and child.text:
                next_token = child.text.strip()

        if not is_truncated or not next_token:
            break
        continuation_token = next_token

    return entries


def _s3_url(key: str) -> str:
    return f"{OPENNEURO_S3_BASE}/{urllib.parse.quote(key, safe='/')}"


def _plan_ds007338() -> list[PlannedFile]:
    entries = list_openneuro_s3("ds007338/")
    return [
        PlannedFile(dataset="ds007338", url=_s3_url(key), rel_path=key, size_bytes=size)
        for key, size in entries
    ]


def _plan_ds004348_wake(max_wake_edfs: int) -> list[PlannedFile]:
    root_entries = list_openneuro_s3("ds004348/")
    planned: list[PlannedFile] = []
    wake_edfs: list[tuple[str, int]] = []

    for key, size in root_entries:
        rel = key.removeprefix("ds004348/")
        filename = rel.rsplit("/", 1)[-1]
        if rel in _DS004348_META_NAMES:
            planned.append(
                PlannedFile(dataset="ds004348_wake", url=_s3_url(key), rel_path=key, size_bytes=size)
            )
        elif key.startswith("ds004348/sourcedata/"):
            if filename in _DS004348_META_NAMES:
                planned.append(
                    PlannedFile(
                        dataset="ds004348_wake", url=_s3_url(key), rel_path=key, size_bytes=size
                    )
                )
            elif key.endswith("_wake_psg.edf"):
                wake_edfs.append((key, size))

    wake_edfs.sort(key=lambda pair: (pair[1], pair[0]))
    if max_wake_edfs > 0:
        wake_edfs = wake_edfs[:max_wake_edfs]
    for key, size in wake_edfs:
        planned.append(
            PlannedFile(dataset="ds004348_wake", url=_s3_url(key), rel_path=key, size_bytes=size)
        )
    return planned


def _plan_ds006036() -> list[PlannedFile]:
    entries = list_openneuro_s3("ds006036/")
    planned: list[PlannedFile] = []
    for key, size in entries:
        if "/derivatives/" in key:
            continue
        rel = key.removeprefix("ds006036/")
        if rel in _DS006036_ROOT_FILES:
            planned.append(
                PlannedFile(dataset="ds006036", url=_s3_url(key), rel_path=key, size_bytes=size)
            )
            continue
        if _SUB_EEG_RE.match(rel) and rel.endswith(_DS006036_EEG_SUFFIXES):
            planned.append(
                PlannedFile(dataset="ds006036", url=_s3_url(key), rel_path=key, size_bytes=size)
            )
    return planned


def _plan_ds007526_rest() -> list[PlannedFile]:
    entries = list_openneuro_s3("ds007526/")
    planned: list[PlannedFile] = []
    for key, size in entries:
        if "/derivatives/" in key:
            continue
        rel = key.removeprefix("ds007526/")
        if rel in _DS007526_ROOT_FILES:
            planned.append(
                PlannedFile(dataset="ds007526_rest", url=_s3_url(key), rel_path=key, size_bytes=size)
            )
            continue
        if _SUB_EEG_RE.match(rel) and "task-rest" in rel and "task-walk" not in rel:
            planned.append(
                PlannedFile(dataset="ds007526_rest", url=_s3_url(key), rel_path=key, size_bytes=size)
            )
    return planned


def _plan_eeget_als() -> list[PlannedFile]:
    try:
        raw_json = _http_get_bytes(FIGSHARE_ARTICLE_API, timeout=30.0)
        payload = json.loads(raw_json.decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        print(
            f"[warning] Figshare API unreachable for eeget_als ({exc}); skipping eeget_als.",
            file=sys.stderr,
        )
        return []

    files = payload.get("files", [])
    if not isinstance(files, list):
        print("[warning] Unexpected Figshare API response for eeget_als.", file=sys.stderr)
        return []

    planned: list[PlannedFile] = []
    for entry in files:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name", ""))
        download_url = str(entry.get("download_url", ""))
        size_bytes = int(entry.get("size", 0) or 0)
        if not name or not download_url:
            continue
        if name.lower().endswith(".zip") or "eeget-als" in name.lower():
            safe_name = Path(name).name
            if not safe_name or safe_name in {".", ".."}:
                continue
            planned.append(
                PlannedFile(
                    dataset="eeget_als",
                    url=download_url,
                    rel_path=f"eeget_als/{safe_name}",
                    size_bytes=size_bytes,
                )
            )
    if not planned:
        print("[warning] No zip file found in Figshare article 24485689.", file=sys.stderr)
    return planned


def plan_dataset(
    dataset: str,
    *,
    max_wake_edfs: int = 5,
    max_files: int | None = None,
) -> list[PlannedFile]:
    """Resolve remote file list for a single dataset key."""
    planners: dict[str, Callable[[], list[PlannedFile]]] = {
        "ds007338": _plan_ds007338,
        "ds004348_wake": lambda: _plan_ds004348_wake(max_wake_edfs=max_wake_edfs),
        "ds006036": _plan_ds006036,
        "ds007526_rest": _plan_ds007526_rest,
        "eeget_als": _plan_eeget_als,
    }
    if dataset in SKIPPED_HUGE_DATASETS:
        raise ValueError(f"Refusing dataset '{dataset}': {SKIPPED_HUGE_DATASETS[dataset]}")
    if dataset not in planners:
        raise ValueError(f"Unsupported dataset '{dataset}'")

    files = planners[dataset]()
    if max_files is not None and max_files > 0:
        files = files[:max_files]
    return files


def _existing_file_matches(dest: Path, expected_size: int) -> bool:
    return dest.is_file() and expected_size > 0 and dest.stat().st_size == expected_size


def _check_disk_space(out_dir: Path, required_bytes: int, min_free_gb: float) -> None:
    target = out_dir if out_dir.exists() else out_dir.parent
    while not target.exists() and target != target.parent:
        target = target.parent
    usage = shutil.disk_usage(target)
    min_free_bytes = int(min_free_gb * (1024**3))
    projected_free = usage.free - required_bytes
    if projected_free < min_free_bytes:
        raise RuntimeError(
            f"Insufficient disk space on {target}: free={_format_gb(usage.free)}, "
            f"planned_remaining={_format_gb(required_bytes)}, "
            f"projected_free={_format_gb(projected_free)} < min_free={min_free_gb:.2f} GB. "
            "Aborting download."
        )


def _download_file(planned: PlannedFile, dest: Path, timeout: float = 120.0) -> int:
    """Stream ``planned.url`` to ``dest.part`` with HTTP Range resume, then atomic replace."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.with_suffix(dest.suffix + ".part")
    last_err: Exception | None = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            existing = part_path.stat().st_size if part_path.is_file() else 0
            headers = {"User-Agent": USER_AGENT}
            if existing > 0 and (planned.size_bytes == 0 or existing < planned.size_bytes):
                headers["Range"] = f"bytes={existing}-"
            req = urllib.request.Request(planned.url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status_code = getattr(resp, "status", 200)
                if existing > 0 and status_code == 206:
                    mode = "ab"
                    written = existing
                else:
                    mode = "wb"
                    written = 0
                with part_path.open(mode) as fh:
                    while True:
                        chunk = resp.read(CHUNK_BYTES)
                        if not chunk:
                            break
                        fh.write(chunk)
                        written += len(chunk)
            if planned.size_bytes > 0 and written != planned.size_bytes:
                if written > planned.size_bytes:
                    part_path.unlink(missing_ok=True)
                raise OSError(
                    f"Size mismatch for {planned.rel_path}: got {written}, expected {planned.size_bytes}"
                )
            os.replace(part_path, dest)
            return written
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
            # Keep .part for Range resume on transient read/network drops; drop only on hard 4xx.
            if isinstance(exc, urllib.error.HTTPError) and 400 <= exc.code < 500 and exc.code != 429:
                if exc.code == 416 and part_path.exists():
                    part_path.unlink(missing_ok=True)
                raise
            if attempt < MAX_RETRIES:
                wait_s = min(30.0, RETRY_BACKOFF_BASE_S**attempt * 2.0)
                print(
                    f"  [retry {attempt}/{MAX_RETRIES}] {planned.rel_path}: {exc}; sleeping {wait_s:.1f}s",
                    file=sys.stderr,
                )
                time.sleep(wait_s)

    assert last_err is not None
    raise last_err


def _expand_datasets(requested: Sequence[str]) -> list[str]:
    expanded: list[str] = []
    for item in requested:
        names = COMPACT_DATASETS if item == "all_compact" else (item,)
        for name in names:
            if name not in expanded:
                expanded.append(name)
    return expanded


def download_datasets(
    datasets: Sequence[str],
    *,
    out_dir: Path,
    min_free_gb: float = 4.0,
    max_wake_edfs: int = 5,
    max_files: int | None = None,
    dry_run: bool = False,
) -> list[DatasetDownloadSummary]:
    """Plan, check disk space, and optionally download the selected datasets."""
    selected = _expand_datasets(datasets)
    plans: dict[str, list[PlannedFile]] = {}
    remaining_bytes = 0

    for ds in selected:
        files = plan_dataset(ds, max_wake_edfs=max_wake_edfs, max_files=max_files)
        plans[ds] = files
        for pf in files:
            dest = out_dir / pf.rel_path
            if not _existing_file_matches(dest, pf.size_bytes):
                remaining_bytes += pf.size_bytes

    _check_disk_space(out_dir, required_bytes=remaining_bytes, min_free_gb=min_free_gb)

    summaries: list[DatasetDownloadSummary] = []
    for ds in selected:
        start = time.monotonic()
        files = plans[ds]
        total_bytes = sum(f.size_bytes for f in files)
        print(f"\n[{ds}] planned={len(files)} files ({_format_mb(total_bytes)})")

        downloaded_files = 0
        skipped_files = 0
        downloaded_bytes = 0
        skipped_bytes = 0

        for idx, pf in enumerate(files, start=1):
            dest = (out_dir / pf.rel_path).resolve()
            if not dest.is_relative_to(out_dir.resolve()):
                raise RuntimeError(f"Refusing path outside out_dir: {pf.rel_path}")
            if _existing_file_matches(dest, pf.size_bytes):
                skipped_files += 1
                skipped_bytes += pf.size_bytes
                if dry_run:
                    print(f"  [skip] {pf.rel_path} ({_format_mb(pf.size_bytes)})")
                continue

            if dry_run:
                print(f"  [plan] {pf.rel_path} ({_format_mb(pf.size_bytes)})")
                continue

            print(
                f"  [{idx}/{len(files)}] downloading {pf.rel_path} ({_format_mb(pf.size_bytes)})...",
                flush=True,
            )
            written = _download_file(pf, dest)
            downloaded_files += 1
            downloaded_bytes += written

        elapsed = time.monotonic() - start
        summary = DatasetDownloadSummary(
            dataset=ds,
            planned_files=len(files),
            downloaded_files=downloaded_files,
            skipped_files=skipped_files,
            downloaded_bytes=downloaded_bytes,
            skipped_bytes=skipped_bytes,
            elapsed_seconds=round(elapsed, 2),
            dry_run=dry_run,
        )
        summaries.append(summary)
        print(
            f"[{ds}] done: downloaded={downloaded_files} ({_format_mb(downloaded_bytes)}), "
            f"skipped={skipped_files} ({_format_mb(skipped_bytes)}), elapsed={elapsed:.2f}s"
        )

    return summaries


def build_parser() -> argparse.ArgumentParser:
    skipped_note = "; ".join(f"{k} ({v})" for k, v in SKIPPED_HUGE_DATASETS.items())
    parser = argparse.ArgumentParser(
        description=(
            "Download compact public EEG/PSG datasets into data/raw/ for offline training. "
            f"Intentionally excluded datasets: {skipped_note}"
        )
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=ALL_DATASET_CHOICES,
        required=True,
        help="Dataset keys to download, or 'all_compact'.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/raw"),
        help="Destination root directory (default: data/raw).",
    )
    parser.add_argument(
        "--min-free-gb",
        type=float,
        default=4.0,
        help="Minimum free disk space in GB that must remain after downloading (default: 4.0).",
    )
    parser.add_argument(
        "--max-wake-edfs",
        type=int,
        default=5,
        help="Maximum smallest *_wake_psg.edf files to pull from ds004348 (default: 5).",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=None,
        help="Optional per-dataset file count cap for debugging.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List planned files and sizes without downloading anything.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        summaries = download_datasets(
            args.datasets,
            out_dir=args.out_dir,
            min_free_gb=args.min_free_gb,
            max_wake_edfs=args.max_wake_edfs,
            max_files=args.max_files,
            dry_run=args.dry_run,
        )
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print("\nSummary JSON:")
    print(json.dumps([asdict(s) for s in summaries], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
