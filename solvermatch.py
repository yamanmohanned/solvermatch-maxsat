#!/usr/bin/env python3
"""SolverMatch: cost-aware solver selection on ASlib MAXSAT12-PMS.

One canonical implementation shared by the command line, the tests and the Colab
notebook (the notebook inlines this exact file; see ``scripts/build_notebook.py``).

Pipeline in one paragraph
-------------------------
Parse the six pinned ASlib files -> audit them -> lock fold 10 as a holdout ->
build a raw PAR10 cost matrix (instance x solver) -> fit regressors that predict
penalised cost from the 37 structural features -> choose the setting with the
best out-of-fold, feature-cost-aware policy PAR10 on folds 1-9 -> freeze it ->
refit on folds 1-9 and replay the recorded runs on fold 10 once.

Command line (run from any directory)::

    python solvermatch.py run                      # full protocol, writes ./outputs
    python solvermatch.py recommend --bundle outputs/selector_bundle.joblib --instance-id ID
    python solvermatch.py reveal    --bundle outputs/selector_bundle.joblib --instance-id ID
    python solvermatch.py extend    [--with-xgboost cpu|cuda] [--posthoc-holdout]   # OPT-IN extra candidates

Scoring conventions (PAR10)
---------------------------
* success  = recorded status ``ok`` and finite runtime <= cutoff
* cost     = runtime (+ feature extraction cost for the learned policy) on success
* failure  = ``10 * cutoff`` penalised seconds; the penalty is NOT stacked on feature cost
* timeouts are censored: the true completion time of a timed-out run is unknown
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import json
import math
import os
import platform
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

__version__ = "1.1.0"
BUNDLE_VERSION = 1

# --------------------------------------------------------------------------------------
# Constants: pinned data revision, expected snapshot, protocol settings
# --------------------------------------------------------------------------------------
SCENARIO_ID = "MAXSAT12-PMS"
DATA_REVISION = "551b22beef8df17de59286b4822ef720e0aa4d6f"
DATA_TREE_URL = f"https://github.com/coseal/aslib_data/tree/{DATA_REVISION}/{SCENARIO_ID}"
RAW_BASE = f"https://raw.githubusercontent.com/coseal/aslib_data/{DATA_REVISION}/{SCENARIO_ID}/"
ASLIB_PAPER_URL = "https://arxiv.org/abs/1506.02465"
SCENARIO_FILES = (
    "description.txt",
    "feature_values.arff",
    "algorithm_runs.arff",
    "feature_runstatus.arff",
    "feature_costs.arff",
    "cv.arff",
)
# SHA-256 of the six files at the pinned revision (verified when the project was built).
EXPECTED_SHA256 = {
    "description.txt": "181c7fd09cb4b23a82f4a2530e98362f4257a91b90c5fb5cb009b7506a89fc49",
    "feature_values.arff": "468b19e0f2a9f8c5cba38120ba9c3b925cd81a91b67269bd0fb46804cccd5707",
    "algorithm_runs.arff": "ed58902832d3a6cd113afac9cc56ca94363c73508001eb788eb4f915e0b7c6f5",
    "feature_runstatus.arff": "82c198f16fb76ac6b05650ca193cd6658bb6ae0a6f442b3b27f9f5d4f71be5e3",
    "feature_costs.arff": "28f5469c145296149746db2862d8ded35253e1b909245d3a7792c820954b652a",
    "cv.arff": "9057f3cd13119df122a610afa26005465e6c0e7ee480f01e74926ca857e3cf8c",
}
# Snapshot the plan documents; differences are reported, never silently accepted.
EXPECTED_SNAPSHOT = {
    "n_instances": 876,
    "n_features": 37,
    "n_solvers": 6,
    "n_runs": 5256,
    "n_ok_runs": 3091,
    "n_unsuccessful_runs": 2165,
    "n_all_fail_instances": 129,
    "n_repetitions": 1,
    "n_folds": 10,
    "cutoff_seconds": 2100.0,
}

SEED = 42
PENALTY_FACTOR = 10            # PAR10
HOLDOUT_FOLD = 10              # locked before any model choice
N_DEV_PARTITIONS = 3           # folds 1-9 grouped by (fold - 1) % 3
MAX_WORKERS = 2                # CPU cap for forests and native threads
MIN_FEATURE_FRACTION = 0.5     # fewer finite inputs than this -> SBS fallback
BOOTSTRAP_RESAMPLES = 10_000
TIE_TOLERANCE = 1e-9
DEFAULT_CACHE_DIR = "data_cache"
DEFAULT_OUT_DIR = "outputs"


# --------------------------------------------------------------------------------------
# Small utilities
# --------------------------------------------------------------------------------------
class ArffError(ValueError):
    """Malformed or unsupported ARFF content."""


class AuditError(RuntimeError):
    """A hard integrity check on the scenario failed."""

    def __init__(self, message: str, audit: dict | None = None):
        super().__init__(message)
        self.audit = audit


class FreezeError(RuntimeError):
    """The holdout was requested without a valid frozen selection."""


class SchemaError(ValueError):
    """Inference input does not match the saved feature schema."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _clean(obj: Any) -> Any:
    """Convert numpy/pandas objects to plain JSON types (NaN/inf -> None)."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist())
    if isinstance(obj, pd.Series):
        return _clean(obj.to_dict())
    if isinstance(obj, Path):
        return str(obj)
    return obj


def write_json(path: Path | str, obj: Any) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_clean(obj), indent=2, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8")
    return sha256_bytes(text.encode("utf-8"))


class Timer:
    """Accumulates wall-clock seconds per named step."""

    def __init__(self) -> None:
        self.records: dict[str, float] = {}
        self._t0 = time.perf_counter()

    @contextlib.contextmanager
    def step(self, name: str):
        t = time.perf_counter()
        try:
            yield
        finally:
            self.records[name] = self.records.get(name, 0.0) + (time.perf_counter() - t)

    def total(self) -> float:
        return time.perf_counter() - self._t0


@contextlib.contextmanager
def cpu_limits(n: int = MAX_WORKERS):
    """Bound native thread pools (OpenMP/BLAS) so nothing oversubscribes the CPU."""
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:  # pragma: no cover - threadpoolctl ships with scikit-learn
        yield
        return
    with threadpool_limits(limits=n):
        yield


def family_of(instance_id: str) -> str:
    """Benchmark family from the instance path (reporting only, never a model input).

    Paths look like ``benchmarks/<track>/<family>/[sub/]<file>``; the family is the folder directly
    under the track (``maxclicque``, ``bcp-syn``...), not a deeper sub-folder.
    """
    parts = str(instance_id).split("/")
    if len(parts) >= 4:
        return parts[2]
    return parts[-2] if len(parts) >= 2 else "unknown"


# --------------------------------------------------------------------------------------
# ARFF parsing (small, dependency-free, strict)
# --------------------------------------------------------------------------------------
@dataclass
class ArffTable:
    relation: str
    columns: list[str]
    kinds: list[str]                       # numeric | string | nominal
    nominal: dict[str, list[str]]
    rows: list[list[Any]]

    def frame(self) -> pd.DataFrame:
        data: dict[str, Any] = {}
        for j, (name, kind) in enumerate(zip(self.columns, self.kinds)):
            col = [r[j] for r in self.rows]
            if kind == "numeric":
                data[name] = np.array([np.nan if v is None else v for v in col], dtype=float)
            else:
                data[name] = pd.Series(col, dtype=object)
        return pd.DataFrame(data)


def _tokenize_arff_values(line: str, where: str) -> list[tuple[str, bool]]:
    """Split a comma separated ARFF row into (text, was_quoted) tokens."""
    tokens: list[tuple[str, bool]] = []
    i, n = 0, len(line)
    while True:
        while i < n and line[i] in " \t":
            i += 1
        if i < n and line[i] in "'\"":
            quote = line[i]
            i += 1
            buf: list[str] = []
            while True:
                if i >= n:
                    raise ArffError(f"{where}: unterminated quoted value")
                c = line[i]
                if c == "\\" and i + 1 < n:
                    buf.append(line[i + 1])
                    i += 2
                    continue
                if c == quote:
                    i += 1
                    break
                buf.append(c)
                i += 1
            tokens.append(("".join(buf), True))
            while i < n and line[i] in " \t":
                i += 1
        else:
            j = i
            while j < n and line[j] != ",":
                j += 1
            tokens.append((line[i:j].strip(), False))
            i = j
        if i >= n:
            break
        if line[i] != ",":
            raise ArffError(f"{where}: expected ',' after value")
        i += 1
    return tokens


def parse_arff(text: str, source: str = "<arff>") -> ArffTable:
    """Parse a dense ARFF document.

    Handles comments (``%``), case-insensitive keywords, quoted names/values, nominal
    attributes, numeric casts and the ``?`` missing marker (becomes NaN / None). Sparse
    rows and date attributes are rejected rather than guessed.
    """
    relation = ""
    columns: list[str] = []
    kinds: list[str] = []
    nominal: dict[str, list[str]] = {}
    rows: list[list[Any]] = []
    in_data = False
    for lineno, raw in enumerate(text.lstrip("﻿").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("%"):
            continue
        where = f"{source}:{lineno}"
        if not in_data:
            low = line.lower()
            if low.startswith("@relation"):
                relation = line[len("@relation"):].strip().strip("'\"")
            elif low.startswith("@attribute"):
                body = line[len("@attribute"):].strip()
                if body[:1] in "'\"":
                    quote = body[0]
                    end = body.find(quote, 1)
                    if end < 0:
                        raise ArffError(f"{where}: unterminated attribute name")
                    name, rest = body[1:end], body[end + 1:].strip()
                else:
                    pieces = body.split(None, 1)
                    if len(pieces) != 2:
                        raise ArffError(f"{where}: attribute needs a name and a type")
                    name, rest = pieces
                tl = rest.lower()
                if rest.startswith("{"):
                    if not rest.endswith("}"):
                        raise ArffError(f"{where}: unterminated nominal set")
                    values = [t for t, _ in _tokenize_arff_values(rest[1:-1], where)]
                    kinds.append("nominal")
                    nominal[name] = values
                elif tl in ("numeric", "real", "integer"):
                    kinds.append("numeric")
                elif tl == "string":
                    kinds.append("string")
                else:
                    raise ArffError(f"{where}: unsupported attribute type '{rest}'")
                columns.append(name)
            elif low.startswith("@data"):
                in_data = True
            else:
                raise ArffError(f"{where}: unexpected header line '{line[:40]}'")
            continue
        if line.startswith("{"):
            raise ArffError(f"{where}: sparse ARFF rows are not supported")
        tokens = _tokenize_arff_values(line, where)
        if len(tokens) != len(columns):
            raise ArffError(f"{where}: expected {len(columns)} values, found {len(tokens)}")
        row: list[Any] = []
        for (value, quoted), name, kind in zip(tokens, columns, kinds):
            if not quoted and value == "?":
                row.append(None)
            elif kind == "numeric":
                try:
                    row.append(float(value))
                except ValueError as exc:
                    raise ArffError(f"{where}: '{value}' is not numeric ({name})") from exc
            elif kind == "nominal":
                if value not in nominal[name]:
                    raise ArffError(f"{where}: '{value}' not in nominal set of {name}")
                row.append(value)
            else:
                row.append(value)
        rows.append(row)
    if not in_data:
        raise ArffError(f"{source}: no @data section")
    return ArffTable(relation, columns, kinds, nominal, rows)


# --------------------------------------------------------------------------------------
# Fetch: pinned download, cache, optional user-supplied copy
# --------------------------------------------------------------------------------------
def _download(url: str, dest: Path, retries: int = 3, timeout: float = 60.0) -> None:
    last: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "solvermatch-maxsat/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = resp.read()
            tmp = dest.with_suffix(dest.suffix + ".part")
            tmp.write_bytes(payload)
            tmp.replace(dest)
            return
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            last = exc
            time.sleep(1.5 * (attempt + 1))
    raise ConnectionError(
        f"Could not download {url} after {retries} attempts ({last}). "
        "Offline? Pass --data-dir (or SOLVERMATCH_DATA_DIR) pointing at a copy of the six "
        f"{SCENARIO_ID} files from revision {DATA_REVISION[:12]}."
    )


def fetch_scenario_files(
    cache_dir: Path | str | None = None,
    data_dir: Path | str | None = None,
    offline: bool = False,
    verify_hash: bool = True,
) -> tuple[Path, dict]:
    """Return ``(directory, info)`` for the six scenario files.

    A user-supplied ``data_dir`` (argument or ``SOLVERMATCH_DATA_DIR``) is used as-is
    after a hash check against the pinned revision. Otherwise the pinned files are
    downloaded once into ``cache_dir/<scenario>/<revision[:12]>/`` and reused.
    """
    data_dir = data_dir or os.environ.get("SOLVERMATCH_DATA_DIR")
    info: dict[str, Any] = {"revision": DATA_REVISION, "tree_url": DATA_TREE_URL, "files": {}}
    if data_dir:
        folder = Path(data_dir).expanduser()
        source = "user-supplied"
    else:
        base = Path(cache_dir or os.environ.get("SOLVERMATCH_CACHE_DIR") or DEFAULT_CACHE_DIR)
        folder = base / SCENARIO_ID / DATA_REVISION[:12]
        folder.mkdir(parents=True, exist_ok=True)
        source = "cache"
    for name in SCENARIO_FILES:
        path = folder / name
        t0 = time.perf_counter()
        origin = source
        if not path.exists():
            if data_dir:
                raise FileNotFoundError(f"{path} is missing from the user-supplied data directory")
            if offline:
                raise FileNotFoundError(f"{path} is not cached and offline mode is on")
            _download(RAW_BASE + name, path)
            origin = "download"
        digest = sha256_file(path)
        matches = digest == EXPECTED_SHA256[name]
        if verify_hash and not matches:
            if origin == "download":
                path.unlink(missing_ok=True)
            raise AuditError(
                f"{name}: sha256 {digest[:12]}... differs from the pinned revision "
                f"({EXPECTED_SHA256[name][:12]}...). Re-download, or pass verify_hash=False "
                "to analyse a different snapshot knowingly."
            )
        info["files"][name] = {
            "path": str(path),
            "bytes": path.stat().st_size,
            "sha256": digest,
            "matches_pinned_revision": matches,
            "origin": origin,
            "seconds": round(time.perf_counter() - t0, 4),
        }
    info["origin"] = source
    return folder, info


# --------------------------------------------------------------------------------------
# Scenario object
# --------------------------------------------------------------------------------------
@dataclass
class Scenario:
    """Everything needed to train and replay, indexed by sorted instance id."""

    cutoff: float
    penalty: float
    feature_names: list[str]
    solvers: list[str]                 # alphabetical = documented tie-break order
    instance_ids: list[str]
    features: pd.DataFrame             # model inputs only (the allowlist)
    feature_ok: pd.Series              # feature extraction status == ok
    overhead: pd.Series                # feature extraction cost charged to the learned policy
    overhead_hypothetical: pd.Series   # True where the cost was missing and a convention applied
    runtime: pd.DataFrame              # recorded solver time (timeouts hold the cutoff: censored)
    status: pd.DataFrame               # recorded run status
    success: pd.DataFrame              # status ok and finite runtime <= cutoff
    cost: pd.DataFrame                 # raw PAR10 penalised cost = regression target
    folds: pd.Series

    def subset(self, ids: Sequence[str]) -> "Scenario":
        ids = sorted(ids)
        return Scenario(
            cutoff=self.cutoff, penalty=self.penalty, feature_names=list(self.feature_names),
            solvers=list(self.solvers), instance_ids=ids,
            features=self.features.loc[ids], feature_ok=self.feature_ok.loc[ids],
            overhead=self.overhead.loc[ids], overhead_hypothetical=self.overhead_hypothetical.loc[ids],
            runtime=self.runtime.loc[ids], status=self.status.loc[ids],
            success=self.success.loc[ids], cost=self.cost.loc[ids], folds=self.folds.loc[ids],
        )

    def __len__(self) -> int:
        return len(self.instance_ids)


def parse_description(text: str) -> dict:
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover
        raise ImportError("PyYAML is required to read description.txt: pip install pyyaml") from exc
    desc = yaml.safe_load(text)
    if not isinstance(desc, dict):
        raise AuditError("description.txt did not parse into a mapping")
    return desc


def _is_integer_valued(values: np.ndarray) -> bool:
    return bool(np.all(np.isfinite(values)) and np.all(values == np.round(values)))


def load_scenario(
    cache_dir: Path | str | None = None,
    data_dir: Path | str | None = None,
    offline: bool = False,
    verify_hash: bool = True,
    strict_snapshot: bool = True,
) -> tuple[Scenario, dict]:
    """Fetch (or reuse) the six files, parse them, audit them, and build a Scenario."""
    folder, info = fetch_scenario_files(cache_dir, data_dir, offline, verify_hash)
    texts = {n: (folder / n).read_text(encoding="utf-8") for n in SCENARIO_FILES}
    desc = parse_description(texts["description.txt"])
    tables = {n: parse_arff(texts[n], n) for n in SCENARIO_FILES if n.endswith(".arff")}
    return build_scenario(desc, tables, info, strict_snapshot=strict_snapshot)


def build_scenario(
    desc: dict,
    tables: Mapping[str, ArffTable],
    file_info: dict | None = None,
    strict_snapshot: bool = True,
    hypothetical_missing_cost: float | None = None,
) -> tuple[Scenario, dict]:
    """Validate the joins and build the cost matrices. Returns ``(scenario, audit)``."""
    checks: list[dict] = []

    def chk(name: str, ok: bool, detail: Any = "", hard: bool = True) -> bool:
        checks.append({"name": name, "passed": bool(ok), "severity": "error" if hard else "warning",
                       "detail": str(detail)})
        return bool(ok)

    def fail_now(msg: str) -> None:
        raise AuditError(msg, {"checks": checks})

    def require() -> None:
        bad = [c for c in checks if not c["passed"] and c["severity"] == "error"]
        if bad:
            fail_now("Audit failed: " + "; ".join(f"{c['name']} ({c['detail']})" for c in bad))

    # ---- metadata -------------------------------------------------------------------------
    cutoff = float(desc["algorithm_cutoff_time"])
    penalty = PENALTY_FACTOR * cutoff
    chk("cutoff parsed from description.txt", cutoff > 0, f"{cutoff} s")
    steps = list(desc.get("default_steps") or [])
    chk("default feature steps present", len(steps) >= 1, steps)
    allow: list[str] = []
    for step in steps:
        allow.extend(desc["feature_steps"][step]["provides"])
    chk("feature allowlist has no duplicates", len(allow) == len(set(allow)), len(allow))
    deterministic = list(desc.get("features_deterministic") or [])
    chk("allowlist equals features_deterministic", set(allow) == set(deterministic),
        f"{len(allow)} provided vs {len(deterministic)} deterministic")
    meta_solvers = sorted(desc["metainfo_algorithms"].keys())
    chk("all solvers deterministic", all(v.get("deterministic") for v in desc["metainfo_algorithms"].values()))
    require()

    fv, runs = tables["feature_values.arff"], tables["algorithm_runs.arff"]
    fstat, fcost, cv = tables["feature_runstatus.arff"], tables["feature_costs.arff"], tables["cv.arff"]

    # ---- headers ----------------------------------------------------------------------------
    fv_cols = fv.columns
    chk("feature_values header = ids + allowlist (any order)",
        fv_cols[:2] == ["instance_id", "repetition"] and set(fv_cols[2:]) == set(allow),
        f"{len(fv_cols) - 2} feature columns")
    chk("runs header", runs.columns == ["instance_id", "repetition", "algorithm", "runtime", "runstatus"], runs.columns)
    chk("feature_runstatus header", fstat.columns[:2] == ["instance_id", "repetition"] and set(steps) <= set(fstat.columns), fstat.columns)
    chk("feature_costs header", fcost.columns[:2] == ["instance_id", "repetition"] and set(steps) <= set(fcost.columns), fcost.columns)
    chk("cv header", cv.columns == ["instance_id", "repetition", "fold"], cv.columns)
    require()

    fvd, rd, fsd, fcd, cvd = fv.frame(), runs.frame(), fstat.frame(), fcost.frame(), cv.frame()

    # ---- keys -------------------------------------------------------------------------------
    for label, df in (("feature_values", fvd), ("feature_runstatus", fsd), ("feature_costs", fcd), ("cv", cvd)):
        chk(f"{label}: no missing ids/repetition", not (df["instance_id"].isna().any() or df["repetition"].isna().any()))
        chk(f"{label}: unique (instance_id, repetition)", not df.duplicated(["instance_id", "repetition"]).any())
    chk("runs: no missing ids/repetition/algorithm",
        not (rd[["instance_id", "repetition", "algorithm"]].isna().any().any()))
    chk("runs: unique (instance_id, repetition, algorithm)",
        not rd.duplicated(["instance_id", "repetition", "algorithm"]).any())
    reps = sorted(set(fvd["repetition"]) | set(rd["repetition"]) | set(cvd["repetition"]))
    chk("single repetition", reps == [1.0], reps)
    require()

    ids_fv = set(fvd["instance_id"])
    same = all(set(d["instance_id"]) == ids_fv for d in (rd, fsd, fcd, cvd))
    chk("identical instance sets across all five tables", same,
        {k: len(set(d["instance_id"])) for k, d in zip(["runs", "status", "costs", "cv"], [rd, fsd, fcd, cvd])})
    require()
    ids = sorted(ids_fv)
    n = len(ids)

    chk("one fold per instance", cvd["instance_id"].is_unique and cvd["fold"].notna().all())
    chk("folds are integers in 1..max", _is_integer_valued(cvd["fold"].to_numpy()) and cvd["fold"].min() >= 1,
        sorted(set(cvd["fold"].astype(int))))
    require()

    # ---- solver coverage and run quality ----------------------------------------------------
    solvers = sorted(set(rd["algorithm"]))
    chk("solver set equals metainfo_algorithms", solvers == meta_solvers, solvers)
    chk("complete instance x solver coverage", len(rd) == n * len(solvers),
        f"{len(rd)} runs vs {n} x {len(solvers)}")
    chk("no missing runtime or status (never converted into a timeout)",
        not (rd["runtime"].isna().any() or rd["runstatus"].isna().any()),
        f"{int(rd['runtime'].isna().sum())} missing runtimes, {int(rd['runstatus'].isna().sum())} missing statuses")
    require()
    ok_mask = rd["runstatus"] == "ok"
    ok_rt = rd.loc[ok_mask, "runtime"].to_numpy()
    chk("finite non-negative runtimes for ok runs", bool(np.all(np.isfinite(ok_rt)) and np.all(ok_rt >= 0)))
    n_ok_over = int((ok_rt > cutoff).sum())
    chk("ok runs finish within the cutoff", n_ok_over == 0, f"{n_ok_over} over cutoff (treated as failures)", hard=False)
    non_ok = rd.loc[~ok_mask]
    chk("non-ok runs record runtime == cutoff (censoring)", bool((non_ok["runtime"] == cutoff).all()),
        f"{int((non_ok['runtime'] != cutoff).sum())} differ", hard=False)
    require()

    # ---- features, status, costs -------------------------------------------------------------
    fvd = fvd.set_index("instance_id").loc[ids]
    X_raw = fvd[allow].to_numpy(dtype=float)
    n_inf = int(np.isinf(X_raw).sum())
    X = X_raw.copy()
    X[~np.isfinite(X)] = np.nan
    n_missing_cells = int(np.isnan(X).sum())
    feats = pd.DataFrame(X, index=pd.Index(ids, name="instance_id"), columns=allow)
    frac_usable = np.isfinite(X).mean(axis=1)
    chk("feature missingness recorded", True,
        f"{n_missing_cells} missing/non-finite cells ({n_inf} infinite); "
        f"{int((frac_usable < MIN_FEATURE_FRACTION).sum())} rows below the {MIN_FEATURE_FRACTION:.0%} usable threshold")

    fsd = fsd.set_index("instance_id").loc[ids]
    fstatus_ok = pd.Series((fsd[steps].astype(str) == "ok").all(axis=1).to_numpy(), index=feats.index)
    chk("feature extraction succeeded for every instance", bool(fstatus_ok.all()),
        f"{int((~fstatus_ok).sum())} not ok", hard=False)

    fcd = fcd.set_index("instance_id").loc[ids]
    cost_sum = fcd[steps].sum(axis=1, skipna=False).to_numpy(dtype=float)
    miss_cost = ~np.isfinite(cost_sum)
    chk("observed feature costs are finite and non-negative",
        bool(np.all(cost_sum[~miss_cost] >= 0)), f"{int(miss_cost.sum())} missing")
    if miss_cost.any():
        fallback_cost = float(desc.get("features_cutoff_time", 0.0)) if hypothetical_missing_cost is None else hypothetical_missing_cost
        chk("missing feature cost -> HYPOTHETICAL charge of the features cutoff", False,
            f"{int(miss_cost.sum())} instances charged {fallback_cost}s (not observed data)", hard=False)
        cost_sum = np.where(miss_cost, fallback_cost, cost_sum)
    overhead = pd.Series(cost_sum, index=feats.index, name="feature_cost")
    require()

    # ---- cost matrices -----------------------------------------------------------------------
    rt = rd.pivot(index="instance_id", columns="algorithm", values="runtime").loc[ids, solvers]
    st = rd.pivot(index="instance_id", columns="algorithm", values="runstatus").loc[ids, solvers]
    success = (st == "ok") & rt.notna() & (rt <= cutoff)
    cost = rt.where(success, penalty)
    rt.index.name = st.index.name = success.index.name = cost.index.name = "instance_id"
    folds = pd.Series(cvd.set_index("instance_id").loc[ids, "fold"].astype(int).to_numpy(), index=feats.index, name="fold")

    # no accidental row multiplication
    chk("joined tables keep exactly one row per instance",
        all(len(x) == n for x in (feats, overhead, fstatus_ok, rt, st, folds)), n)

    all_fail = int((~success.any(axis=1)).sum())
    snapshot = {
        "n_instances": n, "n_features": len(allow), "n_solvers": len(solvers), "n_runs": len(rd),
        "n_ok_runs": int(ok_mask.sum()), "n_unsuccessful_runs": int((~ok_mask).sum()),
        "n_all_fail_instances": all_fail, "n_repetitions": len(reps), "n_folds": int(folds.max()),
        "cutoff_seconds": cutoff,
    }
    diffs = {k: {"expected": EXPECTED_SNAPSHOT[k], "observed": snapshot[k]}
             for k in EXPECTED_SNAPSHOT if snapshot[k] != EXPECTED_SNAPSHOT[k]}
    chk("matches the documented snapshot (876 / 37 / 6 / 5256 / 3091 / 2165 / 129)", not diffs,
        diffs if diffs else "all ten snapshot counts equal", hard=strict_snapshot)
    require()

    scn = Scenario(
        cutoff=cutoff, penalty=penalty, feature_names=list(allow), solvers=solvers, instance_ids=ids,
        features=feats, feature_ok=fstatus_ok, overhead=overhead,
        overhead_hypothetical=pd.Series(miss_cost, index=feats.index), runtime=rt, status=st,
        success=success, cost=cost, folds=folds,
    )
    audit = {
        "scenario": SCENARIO_ID,
        "source": {"pinned_revision": DATA_REVISION, "tree_url": DATA_TREE_URL, "raw_base": RAW_BASE,
                   "paper": ASLIB_PAPER_URL},
        "files": (file_info or {}).get("files", {}),
        "snapshot_observed": snapshot,
        "snapshot_expected": EXPECTED_SNAPSHOT,
        "snapshot_differences": diffs,
        "status_counts": {k: int(v) for k, v in rd["runstatus"].value_counts().items()},
        "per_solver_ok_runs_all_instances": {s: int(success[s].sum()) for s in solvers},
        "feature_allowlist": allow,
        "feature_steps": steps,
        "features_cutoff_time": desc.get("features_cutoff_time"),
        "feature_missing_cells": n_missing_cells,
        "feature_infinite_cells": n_inf,
        "feature_cost_missing_instances": int(miss_cost.sum()),
        "feature_cost_summary_seconds": {k: float(v) for k, v in overhead.describe().items()},
        "max_ok_runtime_seconds": float(np.nanmax(ok_rt)),
        "ok_runs_where_runtime_plus_feature_cost_exceeds_cutoff": int(
            (rd.loc[ok_mask].merge(overhead.rename("fc"), left_on="instance_id", right_index=True)
             .eval("runtime + fc") > cutoff).sum()),
        "fold_sizes": {int(k): int(v) for k, v in folds.value_counts().sort_index().items()},
        "families": {k: int(v) for k, v in pd.Series([family_of(i) for i in ids]).value_counts().items()},
        "solver_order_for_ties": solvers,
        "checks": checks,
        "all_hard_checks_passed": all(c["passed"] for c in checks if c["severity"] == "error"),
        "note": ("Snapshot audit uses aggregate counts over all 876 instances to verify the pinned data. "
                 "No fold-10 outcome is used for exploration, SBS choice or model selection."),
    }
    return scn, audit


def load_feature_row(
    instance_id: str,
    cache_dir: Path | str | None = None,
    data_dir: Path | str | None = None,
    offline: bool = False,
) -> pd.DataFrame:
    """Read only ``feature_values.arff`` and return that instance's allowlisted feature row.

    Used by the demo so a recommendation provably cannot read recorded solver outcomes.
    """
    folder, _ = fetch_scenario_files(cache_dir, data_dir, offline)
    desc = parse_description((folder / "description.txt").read_text(encoding="utf-8"))
    allow: list[str] = []
    for step in desc["default_steps"]:
        allow.extend(desc["feature_steps"][step]["provides"])
    fv = parse_arff((folder / "feature_values.arff").read_text(encoding="utf-8"), "feature_values.arff").frame()
    fv = fv.set_index("instance_id")
    if instance_id not in fv.index:
        raise KeyError(f"unknown instance_id: {instance_id}")
    row = fv.loc[[instance_id], allow].astype(float)
    row.index.name = "instance_id"
    return row


# --------------------------------------------------------------------------------------
# Split: fold 10 is the locked holdout; folds 1-9 become three development partitions
# --------------------------------------------------------------------------------------
@dataclass
class SplitInfo:
    dev_ids: list[str]
    holdout_ids: list[str]
    partition: pd.Series        # dev instance -> 0..2
    manifest: pd.DataFrame
    manifest_csv: str
    manifest_sha256: str

    def summary(self) -> dict:
        return {
            "rule": f"fold {HOLDOUT_FOLD} = locked holdout; folds 1-9 -> development partition (fold-1) % {N_DEV_PARTITIONS}",
            "n_development": len(self.dev_ids),
            "n_holdout": len(self.holdout_ids),
            "partition_sizes": {int(k): int(v) for k, v in self.partition.value_counts().sort_index().items()},
            "manifest_sha256": self.manifest_sha256,
        }


def make_split(folds: pd.Series, holdout_fold: int = HOLDOUT_FOLD, n_partitions: int = N_DEV_PARTITIONS) -> SplitInfo:
    """Build the frozen split from the supplied folds. One fold per instance by construction."""
    if not folds.index.is_unique:
        raise AuditError("duplicate instance in folds")
    ids = sorted(folds.index)
    rows = []
    for i in ids:
        f = int(folds.loc[i])
        if f == holdout_fold:
            rows.append((i, f, "holdout", ""))
        else:
            rows.append((i, f, "development", (f - 1) % n_partitions))
    man = pd.DataFrame(rows, columns=["instance_id", "fold", "role", "dev_partition"])
    csv_text = man.to_csv(index=False, lineterminator="\n")
    dev = man[man["role"] == "development"]
    part = pd.Series(dev["dev_partition"].astype(int).to_numpy(), index=pd.Index(dev["instance_id"], name="instance_id"))
    hold = man.loc[man["role"] == "holdout", "instance_id"].tolist()
    split = SplitInfo(dev["instance_id"].tolist(), hold, part, man, csv_text, sha256_bytes(csv_text.encode("utf-8")))
    verify_split(split, folds, holdout_fold)
    return split


def verify_split(split: SplitInfo, folds: pd.Series, holdout_fold: int = HOLDOUT_FOLD) -> None:
    dev, hold = set(split.dev_ids), set(split.holdout_ids)
    if dev & hold:
        raise AuditError("development and holdout overlap")
    if dev | hold != set(folds.index):
        raise AuditError("split does not cover every instance exactly once")
    if any(int(folds.loc[i]) != holdout_fold for i in hold) or any(int(folds.loc[i]) == holdout_fold for i in dev):
        raise AuditError("holdout is not exactly the locked fold")
    if set(split.partition.index) != dev or set(split.partition.unique()) - set(range(N_DEV_PARTITIONS)):
        raise AuditError("invalid development partitions")


# --------------------------------------------------------------------------------------
# Scoring: replay the recorded runs under the PAR10 budget
# --------------------------------------------------------------------------------------
def replay(scn: Scenario, chosen: pd.Series, overhead: pd.Series | float = 0.0) -> pd.DataFrame:
    """Score one solver choice per instance against the recorded runs.

    solved  = recorded success and (runtime + overhead) <= cutoff
    cost    = runtime + overhead if solved else penalty (the penalty is not stacked on overhead)
    """
    chosen = chosen.reindex(scn.instance_ids)
    col = pd.Index(scn.solvers).get_indexer(chosen.to_numpy())
    if (col < 0).any():
        raise KeyError("a chosen solver is not in the solver list")
    rows = np.arange(len(scn))
    rt = scn.runtime.to_numpy()[rows, col]
    ok = scn.success.to_numpy()[rows, col]
    st = scn.status.to_numpy()[rows, col]
    over = (overhead.reindex(scn.instance_ids).to_numpy(dtype=float) if isinstance(overhead, pd.Series)
            else np.full(len(scn), float(overhead)))
    total = rt + over
    solved = ok & (total <= scn.cutoff)
    cost = np.where(solved, total, scn.penalty)
    return pd.DataFrame({
        "chosen": chosen.to_numpy(), "runtime": rt, "status": st, "overhead": over,
        "total_time": total, "solved": solved, "cost": cost,
        "overhead_made_it_fail": ok & ~solved,
    }, index=pd.Index(scn.instance_ids, name="instance_id"))


def select_sbs(cost: pd.DataFrame) -> tuple[str, pd.Series]:
    """Single Best Solver: lowest mean PAR10 on the given (training) data; ties by name."""
    means = cost.mean(axis=0)
    order = sorted(cost.columns, key=lambda s: (round(float(means[s]), 9), s))
    return order[0], means


def vbs_choice(scn: Scenario) -> pd.Series:
    """Retrospective oracle: best observed solver per instance (ties and all-fail -> first by name)."""
    return pd.Series(scn.cost.idxmin(axis=1).to_numpy(), index=scn.instance_ids, name="vbs")


def summarize_policy(res: pd.DataFrame, label: str = "") -> dict:
    solved = res["solved"].to_numpy()
    n = len(res)
    solved_rt = res.loc[res["solved"], "total_time"]
    return {
        "policy": label, "n": n, "mean_par10": float(res["cost"].mean()),
        "solved": int(solved.sum()), "solved_rate": float(solved.mean()) if n else float("nan"),
        "median_time_solved": float(solved_rt.median()) if len(solved_rt) else None,
        "median_time_solved_n": int(len(solved_rt)),
        "overhead_total_seconds": float(res["overhead"].sum()),
    }


def paired_summary(a_cost: np.ndarray, b_cost: np.ndarray) -> dict:
    """Paired comparison of per-instance costs. diff = a - b (negative favours a)."""
    d = np.asarray(a_cost, float) - np.asarray(b_cost, float)
    return {
        "n": int(len(d)), "mean_diff": float(d.mean()),
        "a_cheaper": int((d < -TIE_TOLERANCE).sum()), "a_costlier": int((d > TIE_TOLERANCE).sum()),
        "tied": int((np.abs(d) <= TIE_TOLERANCE).sum()),
        "total_saved_by_a": float(-d[d < 0].sum()), "total_lost_by_a": float(d[d > 0].sum()),
    }


def relative_reduction(par10_ref: float, par10_new: float) -> float:
    """100 * (PAR10_ref - PAR10_new) / PAR10_ref ; positive favours the new policy."""
    return 100.0 * (par10_ref - par10_new) / par10_ref


def paired_bootstrap(sel_cost: np.ndarray, ref_cost: np.ndarray, n_boot: int = BOOTSTRAP_RESAMPLES,
                     seed: int = SEED, level: float = 0.95) -> dict:
    """Percentile bootstrap over instances for the paired mean difference and relative reduction.

    Approximate and conditional on this split: instances from one benchmark family are
    correlated, so instance-level resampling understates uncertainty.
    """
    sel, ref = np.asarray(sel_cost, float), np.asarray(ref_cost, float)
    n = len(sel)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    ms, mr = sel[idx].mean(axis=1), ref[idx].mean(axis=1)
    lo_q, hi_q = 100 * (1 - level) / 2, 100 * (1 + level) / 2
    diff = ms - mr
    rel = 100.0 * (mr - ms) / mr
    return {
        "method": "percentile bootstrap over instances (paired)", "resamples": n_boot, "seed": seed,
        "nominal_coverage": level, "n_instances": n,
        "mean_diff_selector_minus_sbs": float(np.mean(sel - ref)),
        "mean_diff_ci": [float(np.percentile(diff, lo_q)), float(np.percentile(diff, hi_q))],
        "relative_reduction_pct": float(relative_reduction(ref.mean(), sel.mean())),
        "relative_reduction_ci_pct": [float(np.percentile(rel, lo_q)), float(np.percentile(rel, hi_q))],
        "caveat": ("Approximate and conditional on this single split. Instances from the same benchmark "
                   "family are correlated, so instance-level resampling understates uncertainty and the "
                   "actual coverage is not guaranteed."),
    }


# --------------------------------------------------------------------------------------
# Candidate configurations (a deliberately small, fixed search: two per model family)
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Candidate:
    """One model configuration.

    Families: ``rf`` / ``et`` = one multioutput forest (random / extra trees); ``hgb`` = one boosted regressor per
    solver; ``ens`` = mean of member models; ``hurdle`` = P(solve) x E[runtime | solve] + (1 - P) x penalty per
    solver; ``xgb`` = OPT-IN XGBoost regressor per solver (CPU or CUDA). The four primary candidates use only
    ``rf`` and ``hgb``; the others belong to the opt-in extended search.
    """
    name: str
    family: str
    params: dict
    order: int           # deterministic tie-break: earlier (lower capacity) wins an exact tie

    def label(self) -> str:
        return _family_label(self.family, self.params)


def _family_label(family: str, p: Mapping) -> str:
    if family in ("rf", "et"):
        mf = p.get("max_features", 1.0)
        more = "" if mf == 1.0 else f", max_features={mf}"
        kind = "Random Forest" if family == "rf" else "Extra Trees"
        return f"{kind} ({p['n_estimators']} trees, max_depth={p['max_depth']}, min_leaf={p['min_samples_leaf']}{more})"
    if family == "hgb":
        return (f"Hist. Gradient Boosting ({p['max_iter']} iters, lr={p['learning_rate']}, "
                f"leaves={p['max_leaf_nodes']}, min_leaf={p['min_samples_leaf']})")
    if family == "ens":
        return "Average of " + " + ".join(_family_label(m["family"], m["params"]) for m in p["members"])
    if family == "hurdle":
        return (f"Hurdle (Random Forest P(solve) x runtime if solved; {p['n_estimators']} trees, "
                f"max_depth={p['max_depth']}, min_leaf={p['min_samples_leaf']})")
    if family == "xgb":
        return (f"XGBoost ({p['n_estimators']} rounds, lr={p['learning_rate']}, max_depth={p['max_depth']}, "
                f"device={p.get('device', 'cpu')})")
    return f"{family} {dict(p)}"


def seed_dependent(family: str, p: Mapping) -> bool:
    """Whether the random seed can change the fitted model (deterministic families need one fit, not one per seed)."""
    if family in ("rf", "et", "hurdle"):
        return True
    if family == "ens":
        return any(seed_dependent(m["family"], m["params"]) for m in p["members"])
    if family == "xgb":
        return p.get("subsample", 0.8) < 1.0 or p.get("colsample_bytree", 0.8) < 1.0
    return False         # hgb here: no subsampling and no early stopping, so the seed is irrelevant


def get_candidates(smoke: bool = False) -> list[Candidate]:
    """The four protocol candidates. ``smoke`` shrinks the budget for a fast plumbing check only."""
    n_trees, n_iter = (12, 10) if smoke else (96, 65)
    return [
        Candidate("rf_depth6_leaf8", "rf", dict(n_estimators=n_trees, max_depth=6, min_samples_leaf=8), 0),
        Candidate("rf_depth10_leaf4", "rf", dict(n_estimators=n_trees, max_depth=10, min_samples_leaf=4), 1),
        Candidate("hgb_leaves8_leaf20", "hgb",
                  dict(max_iter=n_iter, learning_rate=0.10, max_leaf_nodes=8, min_samples_leaf=20), 2),
        Candidate("hgb_leaves12_leaf12", "hgb",
                  dict(max_iter=n_iter, learning_rate=0.10, max_leaf_nodes=12, min_samples_leaf=12), 3),
    ]


def candidate_from_dict(d: Mapping, order: int = 0) -> Candidate:
    return Candidate(d["name"], d["family"], dict(d["params"]), int(d.get("order", order)))


EXTENDED_N_SEEDS = 3           # the extended search ranks by the mean over this many seeds
EXTENDED_DIR = "extended"      # sub-folder of the output directory for every extended artifact


def get_extended_candidates(smoke: bool = False, xgb_device: str | None = None) -> list[Candidate]:
    """The opt-in extended candidate list: the four primary candidates first (unchanged), then six more.

    Added on purpose to address two measured weaknesses of the primary search: seed noise (300 trees instead of 96,
    and the extended ranking averages several seeds) and the 21,000 s spike that dominates the raw PAR10 target
    (the ``hurdle`` model predicts the solve probability and the runtime-if-solved separately). ``xgb_device`` adds
    two XGBoost candidates on ``"cpu"`` or ``"cuda"``; ``None`` keeps the dependency list unchanged.
    """
    base = get_candidates(smoke)
    big, iters, hurdle_trees = (12, 10, 12) if smoke else (300, 130, 150)
    n_iter_primary = 10 if smoke else 65
    rf10 = dict(n_estimators=big, max_depth=10, min_samples_leaf=4)
    hgb8 = dict(max_iter=n_iter_primary, learning_rate=0.10, max_leaf_nodes=8, min_samples_leaf=20)
    extra = [
        Candidate("rf_depth10_leaf4_t300", "rf", dict(rf10), 4),
        Candidate("rf_depth14_leaf2_mf05_t300", "rf",
                  dict(n_estimators=big, max_depth=14, min_samples_leaf=2, max_features=0.5), 5),
        Candidate("et_depth14_leaf2_t300", "et", dict(n_estimators=big, max_depth=14, min_samples_leaf=2), 6),
        Candidate("hgb_leaves8_leaf20_lr05", "hgb",
                  dict(max_iter=iters, learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=20), 7),
        Candidate("ens_rf10_t300_hgb8_leaf20", "ens",
                  dict(members=[{"family": "rf", "params": dict(rf10)}, {"family": "hgb", "params": dict(hgb8)}]), 8),
        Candidate("hurdle_rf_depth10_leaf4", "hurdle",
                  dict(n_estimators=hurdle_trees, max_depth=10, min_samples_leaf=4), 9),
    ]
    if xgb_device is not None:
        if xgb_device not in ("cpu", "cuda"):
            raise ValueError("xgb_device must be None, 'cpu' or 'cuda'")
        rounds_a, rounds_b = (10, 10) if smoke else (200, 300)
        extra += [
            Candidate(f"xgb_depth4_lr05_{xgb_device}", "xgb",
                      dict(n_estimators=rounds_a, learning_rate=0.05, max_depth=4, device=xgb_device), 10),
            Candidate(f"xgb_depth6_lr03_{xgb_device}", "xgb",
                      dict(n_estimators=rounds_b, learning_rate=0.03, max_depth=6, device=xgb_device), 11),
        ]
    return base + extra


def gpu_info() -> dict:
    """What accelerator and XGBoost the current machine offers (informational; never required)."""
    import subprocess

    info: dict = {"nvidia_smi": None, "xgboost": None}
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=15)
        if out.returncode == 0 and out.stdout.strip():
            info["nvidia_smi"] = out.stdout.strip().splitlines()
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        import xgboost
        info["xgboost"] = xgboost.__version__
    except ImportError:
        pass
    return info


def xgboost_device_used(model: Any) -> str:
    """Device the XGBoost booster actually trained on (it silently falls back to the CPU without a GPU)."""
    import json

    cfg = json.loads(model.get_booster().save_config())
    return str(cfg["learner"]["generic_param"].get("device", "cpu"))


def _assert_xgboost_device(requested: str, model: Any) -> None:
    used = xgboost_device_used(model)
    if requested.startswith("cuda") != used.startswith("cuda"):
        raise RuntimeError(f"XGBoost was asked to train on '{requested}' but trained on '{used}'. "
                           "XGBoost falls back to the CPU when it finds no usable GPU; use a GPU runtime "
                           "(Colab: Runtime > Change runtime type > T4 GPU) or choose 'cpu'.")


def check_xgboost_device(device: str) -> None:
    """Fail early and clearly when the opt-in XGBoost experiment cannot run on the requested device."""
    try:
        import xgboost as xgb
    except ImportError as exc:
        raise RuntimeError("the XGBoost experiment needs `pip install xgboost` (see requirements-gpu.txt)") from exc
    try:
        model = xgb.XGBRegressor(n_estimators=2, tree_method="hist", device=device, verbosity=0).fit(
            np.arange(20, dtype=float).reshape(10, 2), np.arange(10, dtype=float))
    except Exception as exc:  # noqa: BLE001 - xgboost raises XGBoostError for some missing-CUDA situations
        raise RuntimeError(f"XGBoost could not train on device '{device}': {exc}. "
                           "Use a GPU runtime for 'cuda' or choose 'cpu'.") from exc
    _assert_xgboost_device(device, model)


# --------------------------------------------------------------------------------------
# Input validation for inference
# --------------------------------------------------------------------------------------
def validate_features(features: Any, feature_names: Sequence[str]) -> pd.DataFrame:
    """Return a float64 frame with exactly ``feature_names`` in schema order.

    Accepts a mapping/Series (name -> value), a DataFrame, or a plain sequence/array in
    schema order. Unknown names, duplicate columns, wrong lengths and non-numeric values
    raise ``SchemaError``. Absent names and None/NaN/inf become missing values, which the
    selector either imputes (enough inputs) or answers with the SBS fallback.
    """
    names = list(feature_names)
    if isinstance(features, pd.DataFrame):
        df = features.copy()
    elif isinstance(features, (pd.Series, Mapping)):
        s = pd.Series(features) if not isinstance(features, pd.Series) else features
        df = pd.DataFrame([s.to_dict()])
    else:
        arr = np.asarray(features, dtype=object)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[1] != len(names):
            raise SchemaError(f"expected {len(names)} values in schema order, got shape {arr.shape}")
        df = pd.DataFrame(arr, columns=names)
    cols = [str(c) for c in df.columns]
    if len(set(cols)) != len(cols):
        raise SchemaError("duplicate feature columns")
    unknown = [c for c in cols if c not in names]
    if unknown:
        raise SchemaError(f"unknown feature names (not in the saved schema): {unknown[:5]}")
    df.columns = cols
    out = pd.DataFrame(index=df.index, columns=names, dtype=float)
    for c in cols:
        try:
            out[c] = pd.to_numeric(df[c], errors="raise").astype(float)
        except (ValueError, TypeError) as exc:
            raise SchemaError(f"feature '{c}' contains a non-numeric value") from exc
    vals = out.to_numpy(float)
    vals[~np.isfinite(vals)] = np.nan
    return pd.DataFrame(vals, index=df.index, columns=names)


# --------------------------------------------------------------------------------------
# Model families: fit on imputed features Z and raw penalised costs Y, predict penalised cost per solver
# --------------------------------------------------------------------------------------
def _fit_family(family: str, p: Mapping, Z: np.ndarray, Y: np.ndarray, seed: int, penalty: float) -> Any:
    """Fit one model family on a single training partition (Y: rows x solvers, raw PAR10 seconds)."""
    from sklearn.ensemble import (ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestClassifier,
                                  RandomForestRegressor)

    if family == "rf":
        return RandomForestRegressor(
            n_estimators=p["n_estimators"], max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"],
            max_features=p.get("max_features", 1.0), random_state=seed, n_jobs=MAX_WORKERS).fit(Z, Y)
    if family == "et":
        return ExtraTreesRegressor(
            n_estimators=p["n_estimators"], max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"],
            max_features=p.get("max_features", 1.0), random_state=seed, n_jobs=MAX_WORKERS).fit(Z, Y)
    if family == "hgb":
        return [HistGradientBoostingRegressor(
            max_iter=p["max_iter"], learning_rate=p["learning_rate"], max_leaf_nodes=p["max_leaf_nodes"],
            min_samples_leaf=p["min_samples_leaf"], early_stopping=False, random_state=seed).fit(Z, Y[:, j])
            for j in range(Y.shape[1])]
    if family == "ens":
        return [_fit_family(m["family"], m["params"], Z, Y, seed, penalty) for m in p["members"]]
    if family == "hurdle":
        # a run is solved iff its cost is below the penalty (every ok runtime is <= the cutoff, far below 10 x cutoff)
        solved = Y < penalty - 1e-9
        clf = RandomForestClassifier(
            n_estimators=p["n_estimators"], max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"],
            random_state=seed, n_jobs=MAX_WORKERS).fit(Z, solved.astype(int))
        regs: list[Any] = []
        for j in range(Y.shape[1]):
            m = solved[:, j]
            if m.sum() >= 2:
                regs.append(RandomForestRegressor(
                    n_estimators=p["n_estimators"], max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"],
                    random_state=seed, n_jobs=MAX_WORKERS).fit(Z[m], Y[m, j]))
            else:        # (almost) never solved in training: the runtime term is irrelevant, keep a constant
                regs.append(float(Y[m, j].mean()) if m.any() else 0.0)
        return {"clf": clf, "reg": regs}
    if family == "xgb":
        import xgboost as xgb

        models = []
        for j in range(Y.shape[1]):
            m = xgb.XGBRegressor(
                n_estimators=p["n_estimators"], learning_rate=p["learning_rate"], max_depth=p["max_depth"],
                min_child_weight=p.get("min_child_weight", 3), subsample=p.get("subsample", 0.8),
                colsample_bytree=p.get("colsample_bytree", 0.8), reg_lambda=p.get("reg_lambda", 1.0),
                tree_method="hist", device=p.get("device", "cpu"), random_state=seed, n_jobs=MAX_WORKERS,
                verbosity=0).fit(Z, Y[:, j])
            _assert_xgboost_device(p.get("device", "cpu"), m)
            # A few rows are cheaper to score on the CPU, and a bundle trained on a GPU stays loadable anywhere.
            m.get_booster().set_param({"device": "cpu"})
            m.set_params(device="cpu")
            models.append(m)
        return models
    raise ValueError(f"unknown model family {family}")


def _predict_family(family: str, p: Mapping, models: Any, Z: np.ndarray, penalty: float) -> np.ndarray:
    """Predicted penalised cost per solver (rows x solvers), before clipping."""
    if family in ("rf", "et"):
        return np.asarray(models.predict(Z), dtype=float).reshape(len(Z), -1)
    if family in ("hgb", "xgb"):
        return np.column_stack([m.predict(Z) for m in models]).astype(float)
    if family == "ens":
        parts = [_predict_family(m["family"], m["params"], mod, Z, penalty) for m, mod in zip(p["members"], models)]
        return np.mean(parts, axis=0)
    if family == "hurdle":
        clf, regs = models["clf"], models["reg"]
        proba = clf.predict_proba(Z)
        cols = []
        for j, reg in enumerate(regs):
            classes = list(clf.classes_[j])
            p_solve = proba[j][:, classes.index(1)] if 1 in classes else np.zeros(len(Z))
            runtime = reg.predict(Z) if hasattr(reg, "predict") else np.full(len(Z), float(reg))
            cols.append(p_solve * runtime + (1.0 - p_solve) * penalty)
        return np.column_stack(cols).astype(float)
    raise ValueError(f"unknown model family {family}")


def _single_thread(family: str, p: Mapping, models: Any) -> None:
    """Single-row inference should not pay thread start-up costs."""
    if family in ("rf", "et"):
        models.n_jobs = 1
    elif family == "ens":
        for m, mod in zip(p["members"], models):
            _single_thread(m["family"], m["params"], mod)
    elif family == "hurdle":
        models["clf"].n_jobs = 1
        for r in models["reg"]:
            if hasattr(r, "n_jobs"):
                r.n_jobs = 1
    elif family == "xgb":
        for m in models:
            m.set_params(n_jobs=1, device="cpu")


# --------------------------------------------------------------------------------------
# The selector: imputer + regressors + decision rule, with the SBS fallback
# --------------------------------------------------------------------------------------
class SolverSelector:
    """Predict a penalised cost per solver, recommend the cheapest, fall back to the SBS."""

    def __init__(self, state: dict):
        self.state = state
        self.candidate = candidate_from_dict(state["candidate"])
        self.feature_names: list[str] = list(state["schema"]["feature_names"])
        self.solver_order: list[str] = list(state["solver_order"])
        self.tie_order: list[str] = list(state["tie_order"])
        self.sbs: str = state["sbs"]
        self.cutoff: float = float(state["cutoff"])
        self.penalty: float = float(state["penalty"])
        self.min_feature_fraction: float = float(state["min_feature_fraction"])
        self.imputer = state["imputer"]
        self.models = state["models"]
        self.metadata: dict = state.get("metadata", {})
        self.fit_seconds: float = float(state.get("fit_seconds", float("nan")))
        _single_thread(self.candidate.family, self.candidate.params, self.models)

    # ---- training -----------------------------------------------------------------------
    @classmethod
    def fit(cls, candidate: Candidate, X: pd.DataFrame, cost: pd.DataFrame, *, cutoff: float,
            seed: int = SEED, min_feature_fraction: float = MIN_FEATURE_FRACTION,
            metadata: dict | None = None) -> "SolverSelector":
        """Fit on ONE training partition: imputer, SBS and regressors all see only these rows."""
        from sklearn.impute import SimpleImputer

        t0 = time.perf_counter()
        names, solvers = list(X.columns), list(cost.columns)
        if not X.index.equals(cost.index):
            raise ValueError("features and costs must share the same instance index")
        Xv = X.to_numpy(float).copy()
        Xv[~np.isfinite(Xv)] = np.nan
        usable = np.isfinite(Xv).mean(axis=1) >= min_feature_fraction
        if not usable.any():
            raise ValueError("no training row has enough usable features")
        sbs, means = select_sbs(cost)                       # SBS from this training split only
        tie_order = sorted(solvers, key=lambda s: (round(float(means[s]), 9), s))
        imputer = SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
        Z = imputer.fit_transform(Xv[usable])
        Y = cost.to_numpy(float)[usable]                    # raw penalised seconds (no log transform)
        with cpu_limits():
            models: Any = _fit_family(candidate.family, candidate.params, Z, Y, seed, PENALTY_FACTOR * cutoff)
        state = {
            "bundle_version": BUNDLE_VERSION,
            "schema": {"feature_names": names, "dtype": "float64", "n_features": len(names),
                       "missing_marker": "NaN (None/inf are converted to NaN)"},
            "solver_order": solvers, "tie_order": tie_order, "sbs": sbs,
            "train_mean_par10": {s: float(means[s]) for s in solvers},
            "candidate": {"name": candidate.name, "family": candidate.family, "params": dict(candidate.params),
                          "order": candidate.order},
            "cutoff": cutoff, "penalty": PENALTY_FACTOR * cutoff, "min_feature_fraction": min_feature_fraction,
            "imputer": imputer, "models": models, "seed": seed,
            "n_train_rows": int(len(X)), "n_train_rows_used_for_regression": int(usable.sum()),
            "fit_seconds": time.perf_counter() - t0,
            "metadata": dict(metadata or {}),
        }
        return cls(state)

    # ---- prediction ---------------------------------------------------------------------
    def _raw_predict(self, Z: np.ndarray) -> np.ndarray:
        with cpu_limits():
            return _predict_family(self.candidate.family, self.candidate.params, self.models, Z, self.penalty)

    def predict_costs(self, X: pd.DataFrame, feature_ok: pd.Series | None = None) -> pd.DataFrame:
        """Predicted penalised cost per solver, bounded to [0, penalty]; NaN rows are unusable."""
        Xv = X[self.feature_names].to_numpy(float).copy()
        Xv[~np.isfinite(Xv)] = np.nan
        usable = np.isfinite(Xv).mean(axis=1) >= self.min_feature_fraction
        if feature_ok is not None:
            usable &= feature_ok.reindex(X.index).to_numpy(bool)
        out = np.full((len(X), len(self.solver_order)), np.nan)
        if usable.any():
            out[usable] = np.clip(self._raw_predict(self.imputer.transform(Xv[usable])), 0.0, self.penalty)
        return pd.DataFrame(out, index=X.index, columns=self.solver_order)

    def decide(self, X: pd.DataFrame, feature_ok: pd.Series | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return ``(predicted_costs, decisions)``. Ties go to the lower training PAR10, then name."""
        pred = self.predict_costs(X, feature_ok)
        P = pred[self.tie_order].to_numpy()
        fallback = np.isnan(P).all(axis=1)
        best = np.array(self.tie_order, dtype=object)[np.where(np.isnan(P), np.inf, P).argmin(axis=1)]
        chosen = np.where(fallback, self.sbs, best)
        reason = np.full(len(X), "", dtype=object)
        if feature_ok is not None:
            failed = ~feature_ok.reindex(X.index).to_numpy(bool)
            reason[failed] = "feature_extraction_failed"
            reason[fallback & ~failed] = "insufficient_features"
        else:
            reason[fallback] = "insufficient_features"
        pc = np.array([pred.at[i, c] if not fb else np.nan for i, c, fb in zip(pred.index, chosen, fallback)])
        dec = pd.DataFrame({"chosen": chosen, "used_fallback": fallback, "fallback_reason": reason,
                            "predicted_cost_of_choice": pc}, index=X.index)
        return pred, dec

    # ---- public inference API (same logic for CLI and notebook) -------------------------------
    def recommend_many(self, features: Any) -> pd.DataFrame:
        X = validate_features(features, self.feature_names)
        pred, dec = self.decide(X)
        return pd.concat([dec, pred.add_prefix("pred_")], axis=1)

    def recommend(self, features: Any) -> dict:
        """Rank the solvers for ONE feature row. Reads no recorded outcomes."""
        X = validate_features(features, self.feature_names)
        if len(X) != 1:
            raise SchemaError(f"recommend() takes one feature row, got {len(X)}")
        pred, dec = self.decide(X)
        row = pred.iloc[0]
        if dec["used_fallback"].iloc[0]:
            ranking = [{"rank": 1, "solver": self.sbs, "predicted_par10": None,
                        "note": "training-selected Single Best Solver (fallback)"}]
            reason = dec["fallback_reason"].iloc[0]
        else:
            order = sorted(self.tie_order, key=lambda s: (row[s], self.tie_order.index(s)))
            ranking = [{"rank": k + 1, "solver": s, "predicted_par10": float(row[s])} for k, s in enumerate(order)]
            reason = None
        n_missing = int(X.iloc[0].isna().sum())
        return {
            "recommended_solver": str(dec["chosen"].iloc[0]),
            "used_fallback": bool(dec["used_fallback"].iloc[0]),
            "fallback_reason": reason,
            "ranking": ranking,
            "units": f"predicted PAR10 = penalised seconds (cutoff {self.cutoff:g} s, failure penalty {self.penalty:g})",
            "n_missing_features": n_missing,
            "model": self.candidate.name,
            "training_sbs": self.sbs,
        }

    # ---- persistence ------------------------------------------------------------------------
    def save(self, path: Path | str, metadata: dict | None = None) -> dict:
        """Write the bundle (``joblib``) and a ``.meta.json`` sidecar with its SHA-256."""
        import joblib
        import sklearn

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = dict(self.state.get("metadata", {}))
        meta.update(metadata or {})
        meta["library_versions"] = library_versions()
        meta["sklearn_version_at_save"] = sklearn.__version__
        self.state["metadata"] = meta
        joblib.dump(self.state, path, compress=3)
        side = {
            "bundle_file": path.name, "bundle_sha256": sha256_file(path), "bundle_version": BUNDLE_VERSION,
            "schema": self.state["schema"], "solver_order": self.solver_order, "tie_order": self.tie_order,
            "training_sbs": self.sbs, "cutoff_seconds": self.cutoff, "failure_penalty": self.penalty,
            "min_feature_fraction": self.min_feature_fraction, "candidate": self.state["candidate"],
            "n_train_rows": self.state["n_train_rows"], "seed": self.state["seed"], "metadata": meta,
            "security_note": "joblib bundles are pickles: only load files you trust; the SHA-256 above lets you verify it.",
        }
        write_json(path.with_suffix(".meta.json"), side)
        return side

    @classmethod
    def load(cls, path: Path | str, verify_hash: bool = True) -> "SolverSelector":
        import warnings

        import joblib
        import sklearn

        path = Path(path)
        side_path = path.with_suffix(".meta.json")
        if verify_hash and side_path.exists():
            expected = json.loads(side_path.read_text(encoding="utf-8")).get("bundle_sha256")
            if expected and expected != sha256_file(path):
                raise ValueError(f"{path.name} does not match the SHA-256 recorded in {side_path.name}")
        state = joblib.load(path)
        if state.get("bundle_version") != BUNDLE_VERSION:
            raise ValueError(f"unsupported bundle_version {state.get('bundle_version')}")
        saved = state.get("metadata", {}).get("sklearn_version_at_save")
        if saved and saved != sklearn.__version__:
            warnings.warn(f"bundle was saved with scikit-learn {saved}, running {sklearn.__version__}; "
                          "predictions may differ or loading may fail.")
        return cls(state)


def library_versions() -> dict:
    out = {"python": platform.python_version()}
    for mod in ("numpy", "pandas", "sklearn", "scipy", "joblib", "threadpoolctl", "matplotlib", "yaml"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001
            out[mod] = None
    return out


def error_sums(pred: pd.DataFrame, actual: pd.DataFrame) -> tuple[float, float, int]:
    """Sum of squared / absolute errors and the row count (rows with NaN predictions are skipped)."""
    m = ~pred.isna().any(axis=1).to_numpy()
    if not m.any():
        return 0.0, 0.0, 0
    err = pred.to_numpy()[m] - actual.loc[pred.index[m], pred.columns].to_numpy()
    return float((err ** 2).sum()), float(np.abs(err).sum()), int(m.sum())


def pooled_errors(parts: Sequence[tuple[float, float, int]], n_cols: int) -> dict:
    """RMSE/MAE of predicted vs recorded penalised cost (a diagnostic on a censored target)."""
    rows = sum(p[2] for p in parts)
    if rows == 0:
        return {"rmse": None, "mae": None, "n": 0}
    cells = rows * n_cols
    return {"rmse": float(np.sqrt(sum(p[0] for p in parts) / cells)),
            "mae": float(sum(p[1] for p in parts) / cells), "n": int(rows)}


def regression_errors(pred: pd.DataFrame, actual: pd.DataFrame) -> dict:
    return pooled_errors([error_sums(pred, actual)], pred.shape[1])


# --------------------------------------------------------------------------------------
# Development: three out-of-fold partitions on folds 1-9
# --------------------------------------------------------------------------------------
@dataclass
class DevResult:
    table: pd.DataFrame            # one row per candidate
    decisions: pd.DataFrame        # pooled out-of-fold decisions, long format
    references: dict               # SBS / VBS on the same pooled validation instances
    partition_sbs: dict
    ranking: pd.DataFrame
    chosen: Candidate
    seconds: float


def run_development(scn: Scenario, split: SplitInfo, candidates: Sequence[Candidate], seed: int = SEED,
                    log: Callable[[str], None] | None = None) -> DevResult:
    """Score every candidate on the same three out-of-fold partitions of folds 1-9.

    Only development rows are subset out of ``scn``; fold-10 rows never reach this function's
    fits, SBS choice, preprocessing or scoring. The learned policy pays recorded feature cost.
    """
    t_all = time.perf_counter()
    log = log or (lambda s: None)
    dev = scn.subset(split.dev_ids)
    part = split.partition
    parts = sorted(int(p) for p in part.unique())

    ref_rows, part_sbs, train_ref = [], {}, []
    for p in parts:
        tr, va = dev.subset(part.index[part != p]), dev.subset(part.index[part == p])
        sbs, _ = select_sbs(tr.cost)
        part_sbs[p] = sbs
        r = replay(va, pd.Series(sbs, index=va.instance_ids), 0.0)
        r["partition"], r["solver"] = p, sbs
        v = replay(va, vbs_choice(va), 0.0)
        ref_rows.append((r, v))
        train_ref.append((replay(tr, pd.Series(sbs, index=tr.instance_ids), 0.0), replay(tr, vbs_choice(tr), 0.0)))
    sbs_val = pd.concat([a for a, _ in ref_rows])
    vbs_val = pd.concat([b for _, b in ref_rows])
    sbs_tr = pd.concat([a for a, _ in train_ref])
    vbs_tr = pd.concat([b for _, b in train_ref])
    references = {
        "sbs": {**summarize_policy(sbs_val, "SBS (selected inside each training split)"),
                "train_mean_par10": float(sbs_tr["cost"].mean()), "per_partition_sbs": part_sbs},
        "vbs": {**summarize_policy(vbs_val, "VBS (retrospective oracle)"),
                "train_mean_par10": float(vbs_tr["cost"].mean())},
    }

    rows, all_dec = [], []
    for cand in candidates:
        fit_s, val_parts, tr_parts, val_err, tr_err = 0.0, [], [], [], []
        pred_s = 0.0
        for p in parts:
            tr, va = dev.subset(part.index[part != p]), dev.subset(part.index[part == p])
            sel = SolverSelector.fit(cand, tr.features, tr.cost, cutoff=scn.cutoff, seed=seed)
            fit_s += sel.fit_seconds
            t = time.perf_counter()
            pv, dv = sel.decide(va.features, va.feature_ok)
            pt, dt = sel.decide(tr.features, tr.feature_ok)
            pred_s += time.perf_counter() - t
            rv, rt_ = replay(va, dv["chosen"], va.overhead), replay(tr, dt["chosen"], tr.overhead)
            ro = replay(va, dv["chosen"], 0.0)
            out = pd.concat([dv, rv.drop(columns=["chosen"])], axis=1)
            out["solver_only_cost"] = ro["cost"]
            out["partition"], out["candidate"] = p, cand.name
            out["sbs_solver"] = part_sbs[p]
            out["sbs_cost"] = sbs_val.loc[va.instance_ids, "cost"].to_numpy()
            out["vbs_cost"] = vbs_val.loc[va.instance_ids, "cost"].to_numpy()
            val_parts.append(out)
            tr_parts.append(pd.concat([dt, rt_.drop(columns=["chosen"])], axis=1))
            val_err.append(error_sums(pv, va.cost))
            tr_err.append(error_sums(pt, tr.cost))
        val = pd.concat(val_parts)
        tr_all = pd.concat(tr_parts)
        ev = pooled_errors(val_err, len(scn.solvers))
        et = pooled_errors(tr_err, len(scn.solvers))
        row = {
            "candidate": cand.name, "family": cand.family, "label": cand.label(), "order": cand.order,
            "params": json.dumps(cand.params, sort_keys=True),
            "val_par10": float(val["cost"].mean()), "val_solved": int(val["solved"].sum()), "val_n": int(len(val)),
            "val_par10_solver_only": float(val["solver_only_cost"].mean()),
            "val_fallbacks": int(val["used_fallback"].sum()),
            "train_par10": float(tr_all["cost"].mean()), "train_solved": int(tr_all["solved"].sum()),
            "train_n": int(len(tr_all)),
            "gap_val_minus_train": float(val["cost"].mean() - tr_all["cost"].mean()),
            "val_rmse": ev["rmse"], "val_mae": ev["mae"], "train_rmse": et["rmse"], "train_mae": et["mae"],
            "fit_seconds_total": fit_s, "fit_seconds_mean": fit_s / len(parts), "predict_seconds_total": pred_s,
        }
        rows.append(row)
        all_dec.append(val.reset_index())
        log(f"  {cand.name:<22} val PAR10 {row['val_par10']:9.2f}  train PAR10 {row['train_par10']:9.2f}  "
            f"fit {fit_s:5.2f}s")
    table = pd.DataFrame(rows)
    sbs_p, vbs_p = references["sbs"]["mean_par10"], references["vbs"]["mean_par10"]
    table["val_relative_reduction_vs_sbs_pct"] = [relative_reduction(sbs_p, v) for v in table["val_par10"]]
    table["val_gap_closed_to_vbs_pct"] = [100.0 * (sbs_p - v) / (sbs_p - vbs_p) for v in table["val_par10"]]
    ranking = rank_candidates(table)
    chosen_name = ranking.iloc[0]["candidate"]
    chosen = next(c for c in candidates if c.name == chosen_name)
    return DevResult(table, pd.concat(all_dec, ignore_index=True), references, part_sbs, ranking, chosen,
                     time.perf_counter() - t_all)


def rank_candidates(table: pd.DataFrame) -> pd.DataFrame:
    """Rank by pooled out-of-fold PAR10 (lower is better); exact ties (6 d.p.) go to the earlier candidate."""
    t = table.copy()
    t["_key"] = t["val_par10"].round(6)
    t = t.sort_values(["_key", "order"], kind="mergesort").drop(columns="_key").reset_index(drop=True)
    t.insert(0, "rank", np.arange(1, len(t) + 1))
    return t


def freeze_selection(path: Path | str, split: SplitInfo, dev: DevResult, candidates: Sequence[Candidate],
                     seed: int, mode: str, penalty: float) -> dict:
    """Write the frozen decision. The holdout stage refuses to run without a matching file."""
    keep = ["rank", "candidate", "family", "val_par10", "val_solved", "train_par10", "gap_val_minus_train"]
    payload = {
        "status": "FROZEN before any fold-10 outcome was scored",
        "selection_rule": ("lowest pooled out-of-fold, feature-cost-aware mean PAR10 over folds 1-9; "
                           "exact ties (6 decimals) go to the earlier, lower-capacity candidate"),
        "chosen": {"name": dev.chosen.name, "family": dev.chosen.family, "params": dev.chosen.params,
                   "order": dev.chosen.order, "label": dev.chosen.label()},
        "ranking": dev.ranking[keep].to_dict(orient="records"),
        "candidates_considered": [{"name": c.name, "family": c.family, "params": c.params} for c in candidates],
        "decision_rules": {
            "target": "raw PAR10 penalised cost per solver",
            "prediction_bounds": [0.0, penalty],
            "prediction_bounds_note": "predictions are clipped to [0, 10 x cutoff] penalised seconds",
            "decision": "argmin of predicted cost; ties -> lower training PAR10, then name",
            "fallback": f"training-selected SBS when fewer than {MIN_FEATURE_FRACTION:.0%} of the 37 features are finite or extraction failed",
            "seed": seed,
        },
        "execution_mode": mode,
        "split_manifest_sha256": split.manifest_sha256,
        "holdout_fold": HOLDOUT_FOLD,
        "holdout_opened": False,
    }
    digest = write_json(path, payload)
    return {"sha256": digest, **payload}


def load_frozen(path: Path | str, split: SplitInfo, candidates: Sequence[Candidate]) -> tuple[dict, Candidate, str]:
    path = Path(path)
    if not path.exists():
        raise FreezeError(f"{path} not found: freeze the model selection before opening the holdout")
    text = path.read_text(encoding="utf-8")
    frozen = json.loads(text)
    if frozen.get("split_manifest_sha256") != split.manifest_sha256:
        raise FreezeError("frozen selection was made for a different split manifest")
    c = frozen["chosen"]
    cand = next((x for x in candidates if x.name == c["name"]), None)
    if cand is None or dict(cand.params) != dict(c["params"]) or cand.family != c["family"]:
        raise FreezeError("frozen candidate does not match the candidate list in use")
    return frozen, cand, sha256_bytes(text.encode("utf-8"))


def selection_counts(scn: Scenario, selected: pd.Series) -> dict:
    """Which solver was chosen vs which solver was best, on instances some solver can solve."""
    succ = scn.success.to_numpy()
    solvable = succ.any(axis=1)
    cost = scn.cost.to_numpy()
    is_best = (cost == cost.min(axis=1)[:, None]) & solvable[:, None]
    n_best = is_best.sum(axis=1)
    sel = selected.reindex(scn.instance_ids)
    return {
        "solvable_instances": int(solvable.sum()),
        "no_solver_succeeds": int((~solvable).sum()),
        "selector_chose_on_solvable": {s: int(((sel == s).to_numpy() & solvable).sum()) for s in scn.solvers},
        "selector_chose_all_instances": {s: int((sel == s).sum()) for s in scn.solvers},
        "oracle_unique_best": {s: int((is_best[:, j] & (n_best == 1)).sum()) for j, s in enumerate(scn.solvers)},
        "oracle_tied_best": {s: int((is_best[:, j] & (n_best > 1)).sum()) for j, s in enumerate(scn.solvers)},
        "note": "instances no solver solves are excluded from the oracle columns: every choice fails there",
    }


# --------------------------------------------------------------------------------------
# Final holdout: refit once on folds 1-9, replay once on fold 10
# --------------------------------------------------------------------------------------
@dataclass
class HoldoutResult:
    metrics: dict
    instances: pd.DataFrame
    selector: SolverSelector


def evaluate_holdout(scn: Scenario, split: SplitInfo, freeze_path: Path | str, candidates: Sequence[Candidate],
                     seed: int = SEED, dev_families: Sequence[str] | None = None,
                     label: str | None = None) -> HoldoutResult:
    frozen, cand, frozen_sha = load_frozen(freeze_path, split, candidates)
    dev, hold = scn.subset(split.dev_ids), scn.subset(split.holdout_ids)
    selector = SolverSelector.fit(
        cand, dev.features, dev.cost, cutoff=scn.cutoff, seed=seed,
        metadata={"trained_on": f"official folds 1-9 ({len(dev)} instances)",
                  "frozen_selection_sha256": frozen_sha, "split_manifest_sha256": split.manifest_sha256})
    pred, dec = selector.decide(hold.features, hold.feature_ok)
    sel = replay(hold, dec["chosen"], hold.overhead)               # pays recorded feature cost
    sel_only = replay(hold, dec["chosen"], 0.0)                    # solver-only sensitivity
    sbs_res = replay(hold, pd.Series(selector.sbs, index=hold.instance_ids), 0.0)
    vbs_res = replay(hold, vbs_choice(hold), 0.0)

    inst = pd.DataFrame(index=pd.Index(hold.instance_ids, name="instance_id"))
    inst["family"] = [family_of(i) for i in inst.index]
    inst["fold"] = hold.folds
    inst["feature_cost_seconds"] = hold.overhead
    for s in scn.solvers:
        inst[f"pred_{s}"] = pred[s]
    inst["selected_solver"], inst["used_fallback"] = dec["chosen"], dec["used_fallback"]
    for tag, res in (("selector", sel), ("sbs", sbs_res), ("vbs", vbs_res)):
        inst[f"{tag}_solver"] = res["chosen"]
        inst[f"{tag}_status"] = res["status"]
        inst[f"{tag}_runtime"] = res["runtime"]
        inst[f"{tag}_solved"] = res["solved"]
        inst[f"{tag}_cost"] = res["cost"]
    inst["selector_solver_only_cost"] = sel_only["cost"]
    inst["overhead_made_selection_fail"] = sel["overhead_made_it_fail"]
    inst["all_solvers_failed"] = ~hold.success.any(axis=1)
    inst["selector_minus_sbs"] = inst["selector_cost"] - inst["sbs_cost"]
    inst["selector_minus_vbs"] = inst["selector_cost"] - inst["vbs_cost"]
    for s in scn.solvers:
        inst[f"cost_{s}"] = hold.cost[s]

    pol = {"sbs": summarize_policy(sbs_res, f"SBS = {selector.sbs} (zero feature overhead)"),
           "selector": summarize_policy(sel, f"Selector {cand.name} (pays feature cost)"),
           "selector_solver_only": summarize_policy(sel_only, "Selector, solver time only (sensitivity)"),
           "vbs": summarize_policy(vbs_res, "VBS oracle (zero feature overhead)")}
    p_sbs, p_sel, p_vbs = (pol[k]["mean_par10"] for k in ("sbs", "selector", "vbs"))
    gap = None if abs(p_sbs - p_vbs) < 1e-12 else 100.0 * (p_sbs - p_sel) / (p_sbs - p_vbs)
    unsolved = ~sel["solved"].to_numpy()
    fail_all = inst["all_solvers_failed"].to_numpy()
    same = inst["selected_solver"] == inst["sbs_solver"]
    worse = inst[inst["selector_minus_sbs"] > TIE_TOLERANCE].sort_values("selector_minus_sbs", ascending=False)
    better = inst[inst["selector_minus_sbs"] < -TIE_TOLERANCE].sort_values("selector_minus_sbs")

    unsolved_s = pd.Series(unsolved, index=inst.index)
    avoidable = inst[unsolved_s & ~inst["all_solvers_failed"]]
    sbs_failed_sel_solved = (~inst["sbs_solved"]) & inst["selector_solved"]
    n_h = len(inst)
    decomposition = {
        "selector_solved_where_sbs_failed": {
            "n": int(sbs_failed_sel_solved.sum()),
            "mean_par10_contribution": float(inst.loc[sbs_failed_sel_solved, "selector_minus_sbs"].sum() / n_h)},
        "all_other_instances": {
            "n": int((~sbs_failed_sel_solved).sum()),
            "mean_par10_contribution": float(inst.loc[~sbs_failed_sel_solved, "selector_minus_sbs"].sum() / n_h)},
        "note": "contributions sum to the mean paired difference (selector - SBS); negative favours the selector"}

    def case(i: str, r: pd.Series) -> dict:
        return {"instance_id": i, "family": r["family"], "selected": r["selected_solver"],
                "selected_status": r["selector_status"], "selected_runtime": r["selector_runtime"],
                "selector_cost": r["selector_cost"], "sbs": r["sbs_solver"], "sbs_cost": r["sbs_cost"],
                "vbs": r["vbs_solver"], "vbs_cost": r["vbs_cost"], "difference_vs_sbs": r["selector_minus_sbs"]}

    fam_rows = []
    for fam, g in inst.groupby("family"):
        fam_rows.append({"family": fam, "n": int(len(g)), "sbs_par10": float(g["sbs_cost"].mean()),
                         "selector_par10": float(g["selector_cost"].mean()), "vbs_par10": float(g["vbs_cost"].mean()),
                         "seen_in_development": (fam in set(dev_families)) if dev_families is not None else None})
    reg = regression_errors(pred, hold.cost)
    metrics = {
        "label": label or "FINAL HOLDOUT: official fold 10, locked before model selection, scored once",
        "n_instances": len(hold),
        "chosen_config": {"name": cand.name, "label": cand.label(), "params": cand.params},
        "frozen_selection_sha256": frozen_sha, "split_manifest_sha256": split.manifest_sha256,
        "trained_on": f"official folds 1-9 ({len(dev)} instances); SBS selected on the same {len(dev)}",
        "sbs_solver": selector.sbs, "seed": seed,
        "policies": pol,
        "vs_sbs": {
            "absolute_change_par10_selector_minus_sbs": p_sel - p_sbs,
            "relative_reduction_pct": relative_reduction(p_sbs, p_sel),
            "formula": "100 * (PAR10_SBS - PAR10_selector) / PAR10_SBS; positive favours the selector",
            "solved_difference": pol["selector"]["solved"] - pol["sbs"]["solved"],
            "gap_closed_to_vbs_pct": gap,
            "paired": paired_summary(inst["selector_cost"].to_numpy(), inst["sbs_cost"].to_numpy()),
            "same_solver_as_sbs": {
                "n": int(same.sum()),
                "total_cost_difference_seconds": float((inst.loc[same, "selector_cost"] - inst.loc[same, "sbs_cost"]).sum()),
                "note": "identical solver choice: the only difference is the feature extraction overhead"},
            "different_solver_than_sbs_paired": paired_summary(inst.loc[~same, "selector_cost"].to_numpy(),
                                                              inst.loc[~same, "sbs_cost"].to_numpy()),
            "bootstrap": paired_bootstrap(inst["selector_cost"].to_numpy(), inst["sbs_cost"].to_numpy(), seed=seed),
        },
        "vs_vbs": {"mean_regret_par10": p_sel - p_vbs,
                   "paired": paired_summary(inst["selector_cost"].to_numpy(), inst["vbs_cost"].to_numpy())},
        "solver_only_vs_sbs": {
            "relative_reduction_pct": relative_reduction(p_sbs, pol["selector_solver_only"]["mean_par10"]),
            "overhead_effect_on_par10": p_sel - pol["selector_solver_only"]["mean_par10"]},
        "failure_analysis": {
            "all_solvers_failed_instances": int(fail_all.sum()),
            "note_all_fail": "every policy pays the 21,000 penalty on these instances; they stay in every mean",
            "selector_unsolved": int(unsolved.sum()),
            "avoidable_selector_timeouts_vbs_solves": int((unsolved & ~fail_all).sum()),
            "avoidable_and_sbs_solved": int((unsolved & ~fail_all & inst["sbs_solved"].to_numpy()).sum()),
            "selector_solved_where_sbs_failed": int((sel["solved"].to_numpy() & ~inst["sbs_solved"].to_numpy()).sum()),
            "selector_failed_where_sbs_solved": int((unsolved & inst["sbs_solved"].to_numpy()).sum()),
            "feature_overhead_pushed_a_success_past_cutoff": int(inst["overhead_made_selection_fail"].sum()),
            "fallbacks_to_sbs": int(inst["used_fallback"].sum()),
            "hypothetical_feature_costs_used": int(hold.overhead_hypothetical.sum()),
            "avoidable_timeout_cases": [case(i, r) for i, r in avoidable.iterrows()],
            "irreducible_par10_floor_from_all_fail_instances": float(scn.penalty * fail_all.sum() / n_h),
            "decomposition_of_mean_paired_difference": decomposition,
            "worst_losses_vs_sbs": [case(i, r) for i, r in worse.head(5).iterrows()],
            "largest_savings_vs_sbs": [case(i, r) for i, r in better.head(5).iterrows()],
        },
        "selection_counts": selection_counts(hold, inst["selected_solver"]),
        "regression_diagnostics_holdout": {**reg, "note": "predicted vs recorded penalised cost; the target is censored"},
        "family_descriptive": {
            "label": "DESCRIPTIVE ONLY: small groups, not used for selection, not an unseen-family test",
            "rows": fam_rows,
            "holdout_instances_from_families_seen_in_development":
                int(sum(r["n"] for r in fam_rows if r["seen_in_development"])) if dev_families is not None else None,
        },
        "fit_seconds": selector.fit_seconds,
    }
    return HoldoutResult(metrics, inst, selector)


# --------------------------------------------------------------------------------------
# Extended search (OPT-IN): more candidates ranked on folds 1-9 only, averaged over several seeds
# --------------------------------------------------------------------------------------
POSTHOC_LABEL = ("POST-HOC SECOND LOOK at fold 10: this configuration was chosen on folds 1-9 AFTER the primary frozen "
                 "model had already been scored once on fold 10, so this is not an untouched test")


@dataclass
class ExtendedDevResult:
    table: pd.DataFrame            # one row per candidate, aggregated over seeds (val_par10 = mean over seeds)
    per_seed: pd.DataFrame         # one row per candidate x seed
    references: dict
    ranking: pd.DataFrame
    chosen: Candidate
    decisions_chosen: pd.DataFrame  # pooled out-of-fold decisions of the chosen candidate, first seed
    seeds: tuple
    seconds: float


def run_extended_development(scn: Scenario, split: SplitInfo, candidates: Sequence[Candidate],
                             seeds: Sequence[int] = tuple(SEED + i for i in range(EXTENDED_N_SEEDS)),
                             log: Callable[[str], None] | None = None) -> ExtendedDevResult:
    """Rank candidates by the MEAN pooled out-of-fold PAR10 over ``seeds`` (folds 1-9 only; fold 10 is never touched).

    Averaging over seeds removes most of the seed noise that made the primary near-tie fragile. Deterministic model
    families are fitted once (their result does not depend on the seed) and that row is reused for the other seeds.
    """
    t0 = time.perf_counter()
    log = log or (lambda s: None)
    seeds = tuple(int(s) for s in seeds)
    if not seeds:
        raise ValueError("need at least one seed")
    rows, first = [], None
    for k, seed in enumerate(seeds):
        todo = [c for c in candidates if k == 0 or seed_dependent(c.family, c.params)]
        log(f" seed {seed}: fitting {len(todo)} of {len(candidates)} candidates"
            + ("" if k == 0 else " (the others are seed-independent and reuse the first seed's result)"))
        res = run_development(scn, split, todo, seed, log)
        if k == 0:
            first = res
        for _, r in res.table.iterrows():
            rows.append({**r.to_dict(), "seed": seed, "reused": False})
    assert first is not None
    base = {r["candidate"]: r for r in rows if r["seed"] == seeds[0]}
    for seed in seeds[1:]:                       # fill in the reused rows
        have = {r["candidate"] for r in rows if r["seed"] == seed}
        for name, r in base.items():
            if name not in have:
                rows.append({**r, "seed": seed, "reused": True})
    per_seed = pd.DataFrame(rows)
    order = {c.name: c for c in candidates}
    agg = []
    for name, g in per_seed.groupby("candidate", sort=False):
        c = order[name]
        real = g[~g["reused"]]
        agg.append({
            "candidate": name, "family": c.family, "label": c.label(), "order": c.order,
            "params": json.dumps(c.params, sort_keys=True), "n_seeds": int(len(g)),
            "seed_dependent": bool(seed_dependent(c.family, c.params)),
            "val_par10": float(g["val_par10"].mean()), "val_par10_std_over_seeds": float(g["val_par10"].std(ddof=0)),
            "val_par10_min_over_seeds": float(g["val_par10"].min()), "val_par10_max_over_seeds": float(g["val_par10"].max()),
            "val_par10_first_seed": float(g.loc[g["seed"] == seeds[0], "val_par10"].iloc[0]),
            "val_solved_mean": float(g["val_solved"].mean()), "val_n": int(g["val_n"].iloc[0]),
            "val_par10_solver_only": float(g["val_par10_solver_only"].mean()),
            "val_fallbacks": int(g["val_fallbacks"].sum()),
            "train_par10": float(g["train_par10"].mean()),
            "gap_val_minus_train": float((g["val_par10"] - g["train_par10"]).mean()),
            "val_rmse": float(g["val_rmse"].mean()), "val_mae": float(g["val_mae"].mean()),
            "fit_seconds_total": float(real["fit_seconds_total"].sum()),
            "fit_seconds_mean_per_fit": float(real["fit_seconds_mean"].mean()),
        })
    table = pd.DataFrame(agg)
    sbs_p, vbs_p = first.references["sbs"]["mean_par10"], first.references["vbs"]["mean_par10"]
    table["val_relative_reduction_vs_sbs_pct"] = [relative_reduction(sbs_p, v) for v in table["val_par10"]]
    table["val_gap_closed_to_vbs_pct"] = [100.0 * (sbs_p - v) / (sbs_p - vbs_p) for v in table["val_par10"]]
    ranking = rank_candidates(table)
    chosen = order[ranking.iloc[0]["candidate"]]
    dec = first.decisions
    return ExtendedDevResult(table, per_seed, first.references, ranking, chosen,
                             dec[dec["candidate"] == chosen.name].reset_index(drop=True), seeds,
                             time.perf_counter() - t0)


def freeze_extended(path: Path | str, split: SplitInfo, ext: ExtendedDevResult, candidates: Sequence[Candidate],
                    mode: str, penalty: float, primary_frozen_path: Path | str | None = None) -> dict:
    """Write the extended selection. It never overwrites the primary ``frozen_selection.json``."""
    primary_sha, primary_name = None, None
    if primary_frozen_path is not None and Path(primary_frozen_path).exists():
        text = Path(primary_frozen_path).read_text(encoding="utf-8")
        primary_sha, primary_name = sha256_bytes(text.encode("utf-8")), json.loads(text)["chosen"]["name"]
    keep = ["rank", "candidate", "family", "val_par10", "val_par10_min_over_seeds", "val_par10_max_over_seeds",
            "val_solved_mean", "train_par10", "gap_val_minus_train", "fit_seconds_total"]
    payload = {
        "status": ("EXTENDED SELECTION, chosen on folds 1-9 only. Fold 10 had already been scored once with the "
                   "primary frozen model, so any fold-10 number for this selection is a post-hoc second look."),
        "selection_rule": ("lowest MEAN over seeds of the pooled out-of-fold, feature-cost-aware mean PAR10 on folds 1-9; "
                           "exact ties (6 decimals) go to the earlier candidate"),
        "seeds": list(ext.seeds),
        "chosen": {"name": ext.chosen.name, "family": ext.chosen.family, "params": ext.chosen.params,
                   "order": ext.chosen.order, "label": ext.chosen.label()},
        "ranking": ext.ranking[keep].to_dict(orient="records"),
        "candidates_considered": [{"name": c.name, "family": c.family, "params": c.params} for c in candidates],
        "primary_frozen_selection_sha256": primary_sha, "primary_chosen": primary_name,
        "decision_rules": {
            "target": "raw PAR10 penalised cost per solver (hurdle model: P(solve) x runtime-if-solved + (1-P) x penalty)",
            "prediction_bounds": [0.0, penalty], "decision": "argmin of predicted cost; ties -> lower training PAR10, then name",
            "fallback": f"training-selected SBS when fewer than {MIN_FEATURE_FRACTION:.0%} of the 37 features are finite or extraction failed"},
        "execution_mode": mode, "split_manifest_sha256": split.manifest_sha256, "holdout_fold": HOLDOUT_FOLD,
        "holdout_opened_for_this_selection": False,
    }
    digest = write_json(path, payload)
    return {"sha256": digest, **payload}


def posthoc_vs_primary(post: HoldoutResult, primary_instances: pd.DataFrame, primary_name: str, seed: int) -> dict:
    """Paired comparison of the post-hoc selector with the primary frozen selector on the same fold-10 instances."""
    new = post.instances["selector_cost"].reindex(primary_instances.index)
    old = primary_instances["selector_cost"]
    if new.isna().any():
        raise ValueError("post-hoc and primary holdout results do not cover the same instances")
    return {
        "primary_selector": primary_name,
        "primary_selector_mean_par10": float(old.mean()), "posthoc_selector_mean_par10": float(new.mean()),
        "difference_posthoc_minus_primary": float(new.mean() - old.mean()),
        "relative_reduction_vs_primary_pct": relative_reduction(float(old.mean()), float(new.mean())),
        "solved_primary": int(primary_instances["selector_solved"].sum()),
        "solved_posthoc": int(post.instances["selector_solved"].reindex(primary_instances.index).sum()),
        "paired": paired_summary(new.to_numpy(), old.to_numpy()),
        "bootstrap": paired_bootstrap(new.to_numpy(), old.to_numpy(), seed=seed),
        "note": "negative difference = the post-hoc selector is cheaper; the primary frozen result stays the headline",
    }


# --------------------------------------------------------------------------------------
# Demo: recommendation first (features only), outcome reveal second
# --------------------------------------------------------------------------------------
def demo_instance_id(split: SplitInfo) -> str:
    """Pre-registered rule: the first holdout instance id in sorted order."""
    return sorted(split.holdout_ids)[0]


def recommend_instance(selector: SolverSelector, feature_row: pd.DataFrame, instance_id: str) -> dict:
    """Recommendation from the feature row alone (no runs, statuses or folds are passed in)."""
    rec = selector.recommend(feature_row.loc[[instance_id]])
    rec["instance_id"] = instance_id
    rec["features"] = {k: float(v) for k, v in feature_row.loc[instance_id].items()}
    return rec


def reveal_instance(scn: Scenario, instance_id: str, recommendation: dict) -> dict:
    """Reveal recorded outcomes for an instance and compare them with a prior recommendation."""
    s = scn.subset([instance_id])
    chosen = recommendation["recommended_solver"]
    over = float(s.overhead.iloc[0])
    sel = replay(s, pd.Series(chosen, index=s.instance_ids), s.overhead).iloc[0]
    vbs = replay(s, vbs_choice(s), 0.0).iloc[0]
    table = []
    pred = {r["solver"]: r["predicted_par10"] for r in recommendation["ranking"]}
    for sol in scn.solvers:
        table.append({"solver": sol, "status": s.status.iloc[0][sol], "runtime_seconds": float(s.runtime.iloc[0][sol]),
                      "recorded_par10_cost": float(s.cost.iloc[0][sol]), "predicted_par10": pred.get(sol)})
    anyone = bool(s.success.iloc[0].any())
    if sel["solved"]:
        verdict = (f"{chosen} solved it in {sel['runtime']:.2f} s (+{over:.2f} s feature extraction). "
                   + ("It was the best observed solver." if chosen == vbs["chosen"] or abs(sel["cost"] - vbs["cost"]) < TIE_TOLERANCE
                      else f"The best observed solver was {vbs['chosen']} at {vbs['runtime']:.2f} s."))
    elif anyone:
        verdict = (f"{chosen} did not finish within the cutoff (status {sel['status']}); an avoidable miss, since "
                   f"{vbs['chosen']} solved it in {vbs['runtime']:.2f} s.")
    else:
        verdict = "Every solver timed out on this instance; no recommendation could have succeeded."
    return {
        "instance_id": instance_id, "family": family_of(instance_id),
        "recommended_solver": chosen, "recommended_solved": bool(sel["solved"]),
        "recommended_cost_with_feature_overhead": float(sel["cost"]), "feature_cost_seconds": over,
        "best_observed_solver": vbs["chosen"], "best_observed_cost": float(vbs["cost"]),
        "any_solver_succeeded": anyone, "observed": table, "verdict": verdict,
        "note": "Timeouts are censored: a timed-out run is scored with the 21,000 s penalty, not a measured time.",
    }


# --------------------------------------------------------------------------------------
# Exploration (development folds only)
# --------------------------------------------------------------------------------------
def explore_development(dev: Scenario) -> tuple[dict, pd.DataFrame]:
    """Solver success, failure and winner diversity on folds 1-9, plus a feature summary table."""
    succ = dev.success.to_numpy()
    cost = dev.cost
    any_ok = succ.any(axis=1)
    best = cost.min(axis=1).to_numpy()
    is_best = (cost.to_numpy() == best[:, None]) & any_ok[:, None]
    n_best = is_best.sum(axis=1)
    strict = is_best & (n_best == 1)[:, None]
    tied = is_best & (n_best > 1)[:, None]
    sbs, _ = select_sbs(cost)
    rows = []
    for j, s in enumerate(dev.solvers):
        solved_rt = dev.runtime[s][dev.success[s]]
        rows.append({"solver": s, "solved": int(succ[:, j].sum()), "n": len(dev),
                     "solved_rate": float(succ[:, j].mean()), "failure_rate": float(1 - succ[:, j].mean()),
                     "mean_par10": float(cost[s].mean()),
                     "median_runtime_when_solved": float(solved_rt.median()) if len(solved_rt) else None,
                     "median_runtime_when_solved_n": int(len(solved_rt)),
                     "unique_best_instances": int(strict[:, j].sum()), "tied_best_instances": int(tied[:, j].sum())})
    sbs_j = dev.solvers.index(sbs)
    summary = {
        "label": "DEVELOPMENT folds 1-9 only (789 instances); fold 10 is not used here",
        "n_instances": len(dev), "dev_sbs_all_development": sbs,
        "instances_no_solver_succeeds": int((~any_ok).sum()),
        "instances_with_a_unique_best_solver": int((n_best == 1).sum()),
        "instances_with_tied_best_solvers": int((n_best > 1).sum()),
        "solvers_that_are_uniquely_best_somewhere": int((strict.sum(axis=0) > 0).sum()),
        "solvable_instances_where_sbs_is_not_a_best_solver": int((any_ok & ~is_best[:, sbs_j]).sum()),
        "solvable_instances": int(any_ok.sum()),
        "solvers": rows,
    }
    X = dev.features
    const = [c for c in X.columns if X[c].nunique(dropna=True) <= 1]
    summary["constant_features_in_development"] = const
    summary["constant_feature_note"] = (f"{len(const)} of the {X.shape[1]} features never vary on the development "
                                        "folds (consistent with unit soft-clause weights); trees ignore them")
    fs = pd.DataFrame({
        "feature": X.columns, "n_missing": X.isna().sum().to_numpy(), "min": X.min().to_numpy(),
        "p25": X.quantile(0.25).to_numpy(), "median": X.median().to_numpy(), "p75": X.quantile(0.75).to_numpy(),
        "max": X.max().to_numpy(), "mean": X.mean().to_numpy(), "std": X.std().to_numpy(),
        "n_unique": X.nunique().to_numpy(), "share_zero": (X == 0).mean().to_numpy()})
    return summary, fs


def pick_contrast_pair(dev: Scenario) -> dict | None:
    """Illustrative pair from the DEVELOPMENT folds: two instances whose best solvers differ.

    Rule (fixed before looking at any example): take the two solvers with the most unique wins; for each,
    the first instance in sorted-id order whose best solver is that solver alone, finishes under the
    cutoff and is at least 2x faster than the runner-up.
    """
    cost = dev.cost.to_numpy()
    succ = dev.success.to_numpy()
    best = cost.min(axis=1)
    is_best = (cost == best[:, None]) & succ.any(axis=1)[:, None]
    strict = is_best & (is_best.sum(axis=1) == 1)[:, None]
    top = np.argsort(-strict.sum(axis=0), kind="mergesort")[:2]
    picks = []
    for j in top:
        for k, iid in enumerate(dev.instance_ids):
            if not strict[k, j]:
                continue
            others = np.delete(cost[k], j)
            if others.min() >= 2.0 * cost[k, j]:
                picks.append({"instance_id": iid, "family": family_of(iid), "best_solver": dev.solvers[j],
                              "runtimes": {s: float(dev.runtime.iloc[k][s]) for s in dev.solvers},
                              "status": {s: str(dev.status.iloc[k][s]) for s in dev.solvers},
                              "numVars": float(dev.features.iloc[k]["numVars"]) if "numVars" in dev.features else None,
                              "numClauses": float(dev.features.iloc[k]["numClauses"]) if "numClauses" in dev.features else None})
                break
    return {"label": "ILLUSTRATIVE (development folds, fixed rule)", "instances": picks} if len(picks) == 2 else None


# --------------------------------------------------------------------------------------
# Inference check: reload, reproduce, and time
# --------------------------------------------------------------------------------------
def measure_inference(selector: SolverSelector, features: pd.DataFrame, n_single: int = 200, n_batch: int = 20) -> dict:
    rows = [features.iloc[[k % len(features)]] for k in range(n_single)]
    selector.recommend(rows[0])
    single = []
    for r in rows:
        t = time.perf_counter()
        selector.recommend(r)
        single.append((time.perf_counter() - t) * 1000)
    batch = []
    for _ in range(n_batch):
        t = time.perf_counter()
        selector.recommend_many(features)
        batch.append((time.perf_counter() - t) * 1000)
    return {"single_row_ms_median": float(np.median(single)), "single_row_ms_p95": float(np.percentile(single, 95)),
            "single_row_calls": n_single, "batch_ms_median": float(np.median(batch)), "batch_rows": len(features),
            "note": ("Measured on this machine (single worker). The replay of recorded runtimes excludes this "
                     "latency; it is reported separately and is small next to the 0.00-21.92 s feature costs.")}


# --------------------------------------------------------------------------------------
# Figures (matplotlib Figure API, no pyplot state; PNG)
# --------------------------------------------------------------------------------------
C_SBS, C_SEL, C_SEL2, C_VBS, C_GREY = "#6b7280", "#1f6fb4", "#9cc3e6", "#2a9d5c", "#c7c9cc"


def _fig(w: float, h: float):
    from matplotlib.figure import Figure
    import matplotlib as mpl
    mpl.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11, "axes.spines.top": False,
                         "axes.spines.right": False})
    return Figure(figsize=(w, h), dpi=160, layout="constrained")


def _label_bars(ax, bars, fmt="{:,.0f}", dy=0.0, size=10):
    for b in bars:
        ax.annotate(fmt.format(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()),
                    ha="center", va="bottom", fontsize=size, xytext=(0, 2 + dy), textcoords="offset points")


def _figdir(out_dir: Path | str) -> Path:
    fdir = Path(out_dir) / "figures"
    fdir.mkdir(parents=True, exist_ok=True)
    return fdir


def _short(name: str) -> str:
    return name.replace("comp", "")      # drop only the redundant suffix; keep qmaxsat variants distinguishable

def figure_solver_outcomes(out_dir: Path | str, eda: dict) -> str:
    """Solver success rates and winner diversity (development folds)."""
    fdir, short = _figdir(out_dir), _short
    rows = pd.DataFrame(eda["solvers"])
    fig = _fig(11, 4.4)
    a, b = fig.subplots(1, 2)
    x = np.arange(len(rows))
    bars = a.bar(x, rows["solved_rate"] * 100, color=C_SEL)
    _label_bars(a, bars, "{:.0f}%")
    a.set_xticks(x, [short(s) for s in rows["solver"]], rotation=30, ha="right")
    a.set_ylabel("instances solved within 2,100 s (%)")
    a.set_ylim(0, 100)
    a.set_title("Every solver fails often")
    w = 0.38
    b1 = b.bar(x - w / 2, rows["unique_best_instances"], w, color=C_VBS, label="uniquely fastest")
    b2 = b.bar(x + w / 2, rows["tied_best_instances"], w, color=C_GREY, label="tied for fastest")
    _label_bars(b, b1, "{:.0f}", size=9)
    _label_bars(b, b2, "{:.0f}", size=9)
    b.set_xticks(x, [short(s) for s in rows["solver"]], rotation=30, ha="right")
    b.set_ylabel("instances")
    b.set_title("Different solvers win different instances")
    b.legend(frameon=False, loc="upper left")
    fig.suptitle(f"DEVELOPMENT folds 1-9 (n={eda['n_instances']}): {eda['instances_no_solver_succeeds']} instances are solved by no solver",
                 fontsize=12)
    fig.savefig(fdir / "fig1_solver_outcomes_development.png")
    return "fig1_solver_outcomes_development.png"


def figure_feature_examples(out_dir: Path | str, dev_scn: Scenario) -> str:
    """Examples of the structural input features (development folds)."""
    fdir = _figdir(out_dir)
    feats = [f for f in ("numVars", "numClauses", "perc_soft", "var_clauses_ratio", "pnr_var_mean", "horn")
             if f in dev_scn.features.columns]
    fig = _fig(11, 6)
    axes = fig.subplots(2, 3).ravel()
    for ax, f in zip(axes, feats):
        v = dev_scn.features[f].dropna().to_numpy()
        use_log = v.min() > 0 and v.max() / v.min() > 100
        vals = np.log10(v) if use_log else v
        ax.hist(vals, bins=30, color=C_SEL, edgecolor="white")
        ax.set_xlabel(f"log10({f})" if use_log else f)
        ax.set_ylabel("instances")
    fig.suptitle("DEVELOPMENT folds 1-9: examples of the 37 structural input features", fontsize=12)
    fig.savefig(fdir / "fig2_feature_examples_development.png")
    return "fig2_feature_examples_development.png"


def figure_model_selection(out_dir: Path | str, dev: DevResult) -> str:
    """Train vs validation PAR10 per candidate with SBS/VBS references (development)."""
    fdir = _figdir(out_dir)
    t = dev.table.sort_values("order")
    fig = _fig(11, 4.8)
    ax = fig.subplots()
    x = np.arange(len(t))
    w = 0.36
    b1 = ax.bar(x - w / 2, t["train_par10"], w, color=C_SEL2, label="train (in-sample, 2 of 3 partitions)")
    b2 = ax.bar(x + w / 2, t["val_par10"], w, color=C_SEL, label="validation (out-of-fold, 789 decisions)")
    _label_bars(ax, b1, "{:,.0f}", size=9)
    _label_bars(ax, b2, "{:,.0f}", size=9)
    ax.axhline(dev.references["sbs"]["mean_par10"], color=C_SBS, ls="--", lw=1.8,
               label=f"SBS, fixed solver (validation) = {dev.references['sbs']['mean_par10']:,.0f}")
    ax.axhline(dev.references["vbs"]["mean_par10"], color=C_VBS, ls="--", lw=1.8,
               label=f"VBS oracle (validation) = {dev.references['vbs']['mean_par10']:,.0f}")
    labels = [c.replace("_", "\n", 1) for c in t["candidate"]]
    ax.set_xticks(x, labels)
    ax.set_ylabel("mean PAR10 (penalised seconds, lower is better)")
    ax.set_ylim(0, max(dev.references["sbs"]["mean_par10"], t["val_par10"].max()) * 1.42)
    ax.set_title(f"DEVELOPMENT model selection (folds 1-9): chosen = {dev.chosen.name}")
    ax.legend(frameon=False, loc="upper center", ncol=2, fontsize=9)
    fig.savefig(fdir / "fig3_model_selection_development.png")
    return "fig3_model_selection_development.png"


def figure_holdout_comparison(out_dir: Path | str, hold: HoldoutResult) -> str:
    """Mean PAR10 and solved counts on the final holdout."""
    fdir = _figdir(out_dir)
    m = hold.metrics
    pol = m["policies"]
    order = [("sbs", "SBS\n(fixed solver)", C_SBS), ("selector", "Selector\n(+feature cost)", C_SEL),
             ("selector_solver_only", "Selector\n(solver time only)", C_SEL2), ("vbs", "VBS oracle\n(retrospective)", C_VBS)]
    fig = _fig(11, 4.6)
    a, b = fig.subplots(1, 2)
    xs = np.arange(len(order))
    bars = a.bar(xs, [pol[k]["mean_par10"] for k, _, _ in order], color=[c for _, _, c in order])
    _label_bars(a, bars)
    a.set_xticks(xs, [l for _, l, _ in order], fontsize=9)
    a.set_ylabel("mean PAR10 (penalised seconds)")
    a.set_title("Mean PAR10 (lower is better)")
    bars = b.bar(xs, [pol[k]["solved"] for k, _, _ in order], color=[c for _, _, c in order])
    _label_bars(b, bars)
    b.set_xticks(xs, [l for _, l, _ in order], fontsize=9)
    n = m["n_instances"]
    b.set_ylim(0, n)
    ceil_ = n - m["failure_analysis"]["all_solvers_failed_instances"]
    b.axhline(ceil_, color="black", ls=":", lw=1.2, label=f"ceiling: {ceil_} instances are solved by at least one solver")
    b.legend(frameon=False, loc="upper left", fontsize=9)
    b.set_ylabel(f"instances solved (of {n})")
    b.set_title("Solved count (higher is better)")
    fig.suptitle(f"FINAL HOLDOUT, fold 10 (n={n}): frozen model {m['chosen_config']['name']}", fontsize=12)
    fig.savefig(fdir / "fig4_holdout_comparison.png")
    return "fig4_holdout_comparison.png"


def figure_holdout_paired(out_dir: Path | str, hold: HoldoutResult) -> str:
    """Paired selector-vs-SBS analysis on the final holdout."""
    fdir = _figdir(out_dir)
    m = hold.metrics
    n = m["n_instances"]
    inst = hold.instances
    d = inst["selector_minus_sbs"].to_numpy()
    p = m["vs_sbs"]["paired"]
    pd_ = m["vs_sbs"]["different_solver_than_sbs_paired"]
    same_n = m["vs_sbs"]["same_solver_as_sbs"]
    fig = _fig(11, 4.8)
    a, b = fig.subplots(1, 2, width_ratios=[1, 2])
    cats = ["different\nsolver:\ncheaper", "different\nsolver:\ncostlier", "different\nsolver:\ntied", "same solver\n(overhead\nonly)"]
    vals = [pd_["a_cheaper"], pd_["a_costlier"], pd_["tied"], same_n["n"]]
    bars = a.bar(cats, vals, color=[C_VBS, "#c0392b", C_GREY, C_SEL2])
    _label_bars(a, bars, "{:.0f}")
    a.tick_params(axis="x", labelsize=8)
    a.set_ylim(0, max(vals) * 1.3)
    a.set_ylabel("instances")
    a.set_title("Paired outcome vs SBS")
    a.annotate(f"saved {p['total_saved_by_a']:,.0f} s | lost {p['total_lost_by_a']:,.0f} s (all instances)", (0.5, 0.97),
               xycoords="axes fraction", ha="center", va="top", fontsize=8)
    srt = np.sort(d)
    colors = np.where(srt < -TIE_TOLERANCE, C_VBS, np.where(srt > TIE_TOLERANCE, "#c0392b", C_GREY))
    b.bar(np.arange(len(srt)), srt, color=colors, width=1.0)
    b.set_yscale("symlog", linthresh=100)
    b.axhline(0, color="black", lw=0.8)
    b.set_xlabel("held-out instances, sorted by difference")
    b.set_ylabel("selector cost - SBS cost (s, symlog)")
    b.set_title("Where the selector saves and where it loses")
    fig.suptitle(f"FINAL HOLDOUT paired analysis (n={n})", fontsize=12)
    fig.savefig(fdir / "fig5_holdout_paired.png")
    return "fig5_holdout_paired.png"


def figure_solver_choices(out_dir: Path | str, dev_scn: Scenario, hold: HoldoutResult) -> str:
    """Chosen vs oracle-best solver on the solvable holdout instances."""
    fdir, short = _figdir(out_dir), _short
    m = hold.metrics
    sc = m["selection_counts"]
    fig = _fig(11, 4.6)
    ax = fig.subplots()
    sol = dev_scn.solvers
    x = np.arange(len(sol))
    w = 0.38
    chose = [sc["selector_chose_on_solvable"][s_] for s_ in sol]
    uniq = np.array([sc["oracle_unique_best"][s_] for s_ in sol])
    tied = np.array([sc["oracle_tied_best"][s_] for s_ in sol])
    b1 = ax.bar(x - w / 2, chose, w, color=C_SEL, label="selector chose")
    ax.bar(x + w / 2, uniq, w, color=C_VBS, label="oracle: uniquely best")
    ax.bar(x + w / 2, tied, w, bottom=uniq, color=C_GREY, label="oracle: tied for best")
    _label_bars(ax, b1, "{:.0f}", size=9)
    for xi, u, t_ in zip(x, uniq, tied):
        ax.annotate(f"{u}+{t_}" if t_ else f"{u}", (xi + w / 2, u + t_), ha="center", va="bottom", fontsize=9,
                    xytext=(0, 2), textcoords="offset points")
    ax.set_xticks(x, [short(s_) for s_ in sol], rotation=20, ha="right")
    ax.set_ylabel("held-out instances")
    ax.set_title(f"FINAL HOLDOUT: choices vs oracle on the {sc['solvable_instances']} solvable instances "
                 f"({sc['no_solver_succeeds']} unsolvable instances excluded)")
    ax.legend(frameon=False)
    fig.savefig(fdir / "fig6_holdout_solver_choices.png")
    return "fig6_holdout_solver_choices.png"


def make_figures(out_dir: Path | str, dev_scn: Scenario, eda: dict, dev: DevResult, hold: HoldoutResult) -> list[str]:
    """Write all report figures from measured results. Every number plotted comes from the arguments."""
    return [figure_solver_outcomes(out_dir, eda), figure_feature_examples(out_dir, dev_scn),
            figure_model_selection(out_dir, dev), figure_holdout_comparison(out_dir, hold),
            figure_holdout_paired(out_dir, hold), figure_solver_choices(out_dir, dev_scn, hold)]


# --------------------------------------------------------------------------------------
# Pipeline stages (the CLI and the notebook call exactly these)
# --------------------------------------------------------------------------------------
@dataclass
class RunContext:
    out_dir: Path
    cache_dir: Path
    data_dir: Path | None = None
    seed: int = SEED
    smoke: bool = False
    offline: bool = False
    command: str = ""
    timer: Timer = dataclasses.field(default_factory=Timer)
    log: Callable[[str], None] = print

    def __post_init__(self) -> None:
        self.out_dir, self.cache_dir = Path(self.out_dir), Path(self.cache_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

    @property
    def mode(self) -> str:
        return "smoke (reduced budget, NOT for reporting)" if self.smoke else "full protocol"

    def path(self, name: str) -> Path:
        return self.out_dir / name


def stage_load(ctx: RunContext) -> tuple[Scenario, dict]:
    with ctx.timer.step("load_and_audit"):
        scn, audit = load_scenario(ctx.cache_dir, ctx.data_dir, ctx.offline)
    audit["fetch_seconds_total"] = sum(f["seconds"] for f in audit["files"].values())
    write_json(ctx.path("audit_summary.json"), audit)
    ctx.log(f"[1] audit ok: {len(scn)} instances, {len(scn.feature_names)} features, {len(scn.solvers)} solvers, "
            f"{audit['snapshot_observed']['n_runs']} runs, cutoff {scn.cutoff:g}s; revision {DATA_REVISION[:12]}")
    return scn, audit


def stage_split(ctx: RunContext, scn: Scenario) -> SplitInfo:
    with ctx.timer.step("split"):
        split = make_split(scn.folds)
        ctx.path("split_manifest.csv").write_text(split.manifest_csv, encoding="utf-8")
        if sha256_file(ctx.path("split_manifest.csv")) != split.manifest_sha256:
            raise AuditError("written manifest does not hash to the recorded value")
        write_json(ctx.path("split_manifest.json"), split.summary())
    ctx.log(f"[2] split locked: {len(split.dev_ids)} development / {len(split.holdout_ids)} holdout (fold {HOLDOUT_FOLD}); "
            f"manifest sha256 {split.manifest_sha256[:12]}")
    return split


def stage_explore(ctx: RunContext, scn: Scenario, split: SplitInfo) -> tuple[dict, Scenario]:
    with ctx.timer.step("explore_development"):
        dev_scn = scn.subset(split.dev_ids)
        eda, fs = explore_development(dev_scn)
        eda["contrast_pair"] = pick_contrast_pair(dev_scn)
        fs.to_csv(ctx.path("feature_summary_development.csv"), index=False)
        write_json(ctx.path("eda_development.json"), eda)
    ctx.log(f"[3] development EDA: {eda['instances_no_solver_succeeds']} unsolved by all, "
            f"{eda['solvers_that_are_uniquely_best_somewhere']} solvers are uniquely best somewhere")
    return eda, dev_scn


def stage_develop(ctx: RunContext, scn: Scenario, split: SplitInfo) -> DevResult:
    cands = get_candidates(ctx.smoke)
    ctx.log(f"[4] development CV: {len(cands)} candidates x {N_DEV_PARTITIONS} out-of-fold partitions")
    with ctx.timer.step("development_cv"):
        dev = run_development(scn, split, cands, ctx.seed, ctx.log)
    dev.table.to_csv(ctx.path("development_candidates.csv"), index=False)
    dev.decisions.to_csv(ctx.path("development_oof_decisions.csv"), index=False)
    write_json(ctx.path("development_metrics.json"), {
        "label": "DEVELOPMENT: pooled out-of-fold results on folds 1-9 (selection evidence, not the final result)",
        "execution_mode": ctx.mode, "seed": ctx.seed, "n_decisions": int(dev.table['val_n'].iloc[0]),
        "folds": "1-9 grouped by (fold-1) % 3", "references": dev.references,
        "candidates": dev.table.to_dict(orient="records"), "ranking": dev.ranking[["rank", "candidate", "val_par10"]].to_dict(orient="records"),
        "chosen": {"name": dev.chosen.name, "label": dev.chosen.label()},
        "cv_wall_clock_seconds": dev.seconds})
    return dev


def stage_freeze(ctx: RunContext, scn: Scenario, split: SplitInfo, dev: DevResult) -> dict:
    with ctx.timer.step("freeze"):
        frozen = freeze_selection(ctx.path("frozen_selection.json"), split, dev, get_candidates(ctx.smoke),
                                  ctx.seed, ctx.mode, scn.penalty)
    ctx.log(f"[5] FROZEN before opening fold {HOLDOUT_FOLD}: {dev.chosen.name} (frozen_selection.json sha256 {frozen['sha256'][:12]})")
    return frozen


def stage_holdout(ctx: RunContext, scn: Scenario, split: SplitInfo) -> HoldoutResult:
    dev_fams = sorted({family_of(i) for i in split.dev_ids})
    with ctx.timer.step("holdout_refit_and_replay"):
        res = evaluate_holdout(scn, split, ctx.path("frozen_selection.json"), get_candidates(ctx.smoke), ctx.seed, dev_fams)
    res.metrics["execution_mode"] = ctx.mode
    write_json(ctx.path("holdout_metrics.json"), res.metrics)
    res.instances.to_csv(ctx.path("holdout_instance_results.csv"))
    pd.DataFrame(res.metrics["policies"]).T.reset_index(names="key").to_csv(ctx.path("holdout_policy_summary.csv"), index=False)
    m = res.metrics
    if ctx.smoke:   # a plumbing check must not become a peek at the reduced-budget holdout numbers
        ctx.log(f"[6] holdout stage executed in smoke mode (n={m['n_instances']}); numbers intentionally not printed")
    else:
        ctx.log(f"[6] FINAL HOLDOUT (n={m['n_instances']}): SBS {m['policies']['sbs']['mean_par10']:.2f}  "
                f"selector {m['policies']['selector']['mean_par10']:.2f}  VBS {m['policies']['vbs']['mean_par10']:.2f}  "
                f"-> {m['vs_sbs']['relative_reduction_pct']:+.1f}% vs SBS")
    return res


def stage_bundle(ctx: RunContext, scn: Scenario, split: SplitInfo, hold: HoldoutResult) -> dict:
    hold_feats = scn.subset(split.holdout_ids).features
    with ctx.timer.step("bundle_save_reload"):
        path = ctx.path("selector_bundle.joblib")
        side = hold.selector.save(path, {
            "scenario": SCENARIO_ID, "data_revision": DATA_REVISION, "solvermatch_version": __version__,
            "trained_on_instances_sha256": sha256_bytes("\n".join(split.dev_ids).encode("utf-8")),
            "frozen_selection_sha256": hold.metrics["frozen_selection_sha256"], "execution_mode": ctx.mode})
        loaded = SolverSelector.load(path)
        a, b = hold.selector.recommend_many(hold_feats), loaded.recommend_many(hold_feats)
        same = bool(a["chosen"].equals(b["chosen"]) and np.array_equal(a.filter(like="pred_").to_numpy(), b.filter(like="pred_").to_numpy()))
    lat = measure_inference(loaded, hold_feats)
    rep = {"bundle": path.name, "bundle_sha256": side["bundle_sha256"], "bundle_bytes": path.stat().st_size,
           "reload_reproduces_all_holdout_recommendations_and_costs": same, "n_rows_compared": len(hold_feats),
           "inference_latency": lat, "schema_feature_count": len(loaded.feature_names)}
    write_json(ctx.path("inference_check.json"), rep)
    ctx.log(f"[7] bundle saved ({rep['bundle_bytes'] / 1024:.0f} KiB) and reloaded; identical on {len(hold_feats)} rows: {same}; "
            f"single-row latency {lat['single_row_ms_median']:.1f} ms")
    if not same:
        raise RuntimeError("reloaded bundle does not reproduce the in-memory predictions")
    return rep


def stage_demo_recommend(ctx: RunContext, split: SplitInfo, bundle_path: Path | None = None) -> dict:
    """Recommendation from the saved bundle and ONE feature row (feature_values.arff only). Written first."""
    iid = demo_instance_id(split)
    sel = SolverSelector.load(bundle_path or ctx.path("selector_bundle.joblib"))
    row = load_feature_row(iid, ctx.cache_dir, ctx.data_dir, ctx.offline)      # reads feature_values.arff only
    rec = recommend_instance(sel, row, iid)
    rec["label"] = "DEMO on the first held-out instance id in sorted order (fixed rule; outcomes not read)"
    write_json(ctx.path("demo_recommendation.json"), rec)
    ctx.log(f"[8a] demo recommendation for {iid}: {rec['recommended_solver']} (features only)")
    return rec


def stage_demo_reveal(ctx: RunContext, scn: Scenario, rec: dict) -> dict:
    """Separate step: reveal the recorded outcomes of the demo instance and explain the result."""
    rev = reveal_instance(scn, rec["instance_id"], rec)
    write_json(ctx.path("demo_reveal.json"), rev)
    ctx.log(f"[8b] reveal: {rev['verdict']}")
    return rev


def stage_demo(ctx: RunContext, scn: Scenario, split: SplitInfo, bundle_path: Path | None = None) -> tuple[dict, dict]:
    rec = stage_demo_recommend(ctx, split, bundle_path)
    return rec, stage_demo_reveal(ctx, scn, rec)


def stage_metadata(ctx: RunContext, scn: Scenario, audit: dict, dev: DevResult, hold: HoldoutResult) -> dict:
    cpu = None
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    meta = {
        "project": "SolverMatch", "solvermatch_version": __version__, "solvermatch_py_sha256": sha256_file(__file__),
        "execution_mode": ctx.mode,
        "command": ctx.command, "seed": ctx.seed, "data_revision": DATA_REVISION, "data_tree_url": DATA_TREE_URL,
        "max_cpu_workers": MAX_WORKERS, "accelerator": "none (CPU only)",
        "environment": {"python": sys.version.split()[0], "platform": platform.platform(), "cpu_model": cpu,
                        "logical_cpus": os.cpu_count(), "libraries": library_versions()},
        "wall_clock_seconds": {**{k: round(v, 3) for k, v in ctx.timer.records.items()},
                               "total_so_far": round(ctx.timer.total(), 3)},
        "data_files": {k: {"sha256": v["sha256"], "origin": v["origin"]} for k, v in audit["files"].items()},
        "holdout_result_headline": {"selector_par10": hold.metrics["policies"]["selector"]["mean_par10"],
                                    "sbs_par10": hold.metrics["policies"]["sbs"]["mean_par10"],
                                    "vbs_par10": hold.metrics["policies"]["vbs"]["mean_par10"]},
    }
    write_json(ctx.path("run_metadata.json"), meta)
    return meta


def run_pipeline(ctx: RunContext, figures: bool = True) -> dict:
    """The full protocol in the mandated order. Fold 10 is first scored in stage_holdout."""
    ctx.log(f"SolverMatch {__version__} | mode: {ctx.mode} | seed {ctx.seed} | out {ctx.out_dir}")
    scn, audit = stage_load(ctx)
    split = stage_split(ctx, scn)
    eda, dev_scn = stage_explore(ctx, scn, split)
    dev = stage_develop(ctx, scn, split)
    stage_freeze(ctx, scn, split, dev)
    hold = stage_holdout(ctx, scn, split)
    stage_bundle(ctx, scn, split, hold)
    stage_demo(ctx, scn, split)
    if figures:
        with ctx.timer.step("figures"):
            made = make_figures(ctx.out_dir, dev_scn, eda, dev, hold)
        ctx.log(f"[9] {len(made)} figures written to {ctx.out_dir / 'figures'}")
    meta = stage_metadata(ctx, scn, audit, dev, hold)
    ctx.log(f"done in {ctx.timer.total():.1f} s wall-clock")
    return {"scenario": scn, "audit": audit, "split": split, "eda": eda, "dev": dev, "holdout": hold, "metadata": meta}


# --------------------------------------------------------------------------------------
# Extended search stages (OPT-IN; the primary protocol above never calls these)
# --------------------------------------------------------------------------------------
def stage_extended(ctx: RunContext, scn: Scenario, split: SplitInfo, xgb_device: str | None = None,
                   n_seeds: int = EXTENDED_N_SEEDS) -> ExtendedDevResult:
    """Development-only search over more candidates; writes ``<out>/extended/`` and its own frozen file."""
    if xgb_device is not None:
        check_xgboost_device(xgb_device)
    cands = get_extended_candidates(ctx.smoke, xgb_device)
    seeds = tuple(ctx.seed + i for i in range(n_seeds))
    out = ctx.out_dir / EXTENDED_DIR
    out.mkdir(parents=True, exist_ok=True)
    ctx.log(f"[X1] EXTENDED development search (folds 1-9 only): {len(cands)} candidates, seeds {list(seeds)}"
            + (f", XGBoost on {xgb_device}" if xgb_device else ""))
    with ctx.timer.step("extended_development_cv"):
        ext = run_extended_development(scn, split, cands, seeds, ctx.log)
    ext.table.to_csv(out / "extended_candidates.csv", index=False)
    ext.per_seed.to_csv(out / "extended_per_seed.csv", index=False)
    ext.decisions_chosen.to_csv(out / "extended_oof_decisions_chosen.csv", index=False)
    frozen = freeze_extended(out / "extended_frozen_selection.json", split, ext, cands, ctx.mode, scn.penalty,
                             ctx.path("frozen_selection.json"))
    write_json(out / "extended_development_metrics.json", {
        "label": ("DEVELOPMENT (EXTENDED SEARCH): pooled out-of-fold results on folds 1-9, mean over seeds; "
                  "selection evidence only, fold 10 not used"),
        "execution_mode": ctx.mode, "seeds": list(seeds), "n_decisions": int(ext.table["val_n"].iloc[0]),
        "xgboost_device": xgb_device, "references": ext.references,
        "candidates": ext.table.to_dict(orient="records"),
        "ranking": ext.ranking[["rank", "candidate", "val_par10"]].to_dict(orient="records"),
        "chosen": {"name": ext.chosen.name, "label": ext.chosen.label()},
        "primary_chosen": frozen["primary_chosen"], "cv_wall_clock_seconds": ext.seconds})
    best = ext.ranking.iloc[0]
    ctx.log(f"[X2] extended ranking (mean over {len(seeds)} seeds): best {ext.chosen.name} val PAR10 {best['val_par10']:.2f}"
            f" (primary candidates: " + ", ".join(
                f"{r.candidate} {r.val_par10:.2f}" for r in ext.table.itertuples() if r.order < 4) + ")")
    return ext


def stage_extended_holdout(ctx: RunContext, scn: Scenario, split: SplitInfo) -> HoldoutResult | None:
    """Post-hoc second look at fold 10 for the extended selection. Refuses to run before the primary result exists."""
    out = ctx.out_dir / EXTENDED_DIR
    primary_path, frozen_path = ctx.path("holdout_metrics.json"), out / "extended_frozen_selection.json"
    if not primary_path.exists():
        raise FreezeError(f"{primary_path} not found: the primary protocol must have scored fold 10 first "
                          "(a post-hoc look must never be the first look)")
    if not frozen_path.exists():
        raise FreezeError(f"{frozen_path} not found: run the extended development search first")
    primary = json.loads(primary_path.read_text(encoding="utf-8"))
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    prim_frozen = ctx.path("frozen_selection.json")
    if prim_frozen.exists() and frozen.get("primary_frozen_selection_sha256") not in (None, sha256_file(prim_frozen)):
        raise FreezeError("the extended selection was made against a different primary frozen_selection.json")
    chosen = frozen["chosen"]
    if chosen["name"] == primary["chosen_config"]["name"] and dict(chosen["params"]) == dict(primary["chosen_config"]["params"]):
        note = {"label": POSTHOC_LABEL, "same_configuration_as_primary": True, "chosen": chosen["name"],
                "note": "the extended search picked the primary configuration, so there is no new fold-10 number"}
        write_json(out / "posthoc_holdout_metrics.json", note)
        ctx.log("[X3] the extended search picked the primary configuration: nothing new to score on fold 10")
        return None
    dev_fams = sorted({family_of(i) for i in split.dev_ids})
    with ctx.timer.step("extended_holdout_refit_and_replay"):
        res = evaluate_holdout(scn, split, frozen_path, [candidate_from_dict(chosen)], ctx.seed, dev_fams,
                               label=POSTHOC_LABEL)
    primary_inst = pd.read_csv(ctx.path("holdout_instance_results.csv"), index_col="instance_id")
    res.metrics["vs_primary_selector"] = posthoc_vs_primary(res, primary_inst, primary["chosen_config"]["name"], ctx.seed)
    res.metrics["execution_mode"] = ctx.mode
    write_json(out / "posthoc_holdout_metrics.json", res.metrics)
    res.instances.to_csv(out / "posthoc_holdout_instance_results.csv")
    res.selector.save(out / "extended_selector_bundle.joblib", {
        "scenario": SCENARIO_ID, "data_revision": DATA_REVISION, "solvermatch_version": __version__,
        "posthoc_selection": True, "execution_mode": ctx.mode,
        "extended_frozen_selection_sha256": res.metrics["frozen_selection_sha256"]})
    m, v = res.metrics, res.metrics["vs_primary_selector"]
    if ctx.smoke:
        ctx.log("[X3] post-hoc holdout stage executed in smoke mode; numbers intentionally not printed")
    else:
        ctx.log(f"[X3] POST-HOC fold 10 (n={m['n_instances']}): extended selector {chosen['name']} "
                f"{m['policies']['selector']['mean_par10']:.2f} vs primary frozen selector {v['primary_selector_mean_par10']:.2f}; "
                f"SBS {m['policies']['sbs']['mean_par10']:.2f}  VBS {m['policies']['vbs']['mean_par10']:.2f} "
                "(second look, not an untouched test)")
    return res


def run_extended(ctx: RunContext, n_seeds: int = EXTENDED_N_SEEDS, xgb_device: str | None = None,
                 posthoc_holdout: bool = False) -> dict:
    """Opt-in extension. Reads the same audited data and split; never rewrites the primary artifacts."""
    ctx.log(f"SolverMatch {__version__} | EXTENDED search (opt-in) | mode: {ctx.mode} | seed {ctx.seed} | out {ctx.out_dir}")
    with ctx.timer.step("load_and_audit"):
        scn, _ = load_scenario(ctx.cache_dir, ctx.data_dir, ctx.offline)
    split = make_split(scn.folds)
    ext = stage_extended(ctx, scn, split, xgb_device, n_seeds)
    post = stage_extended_holdout(ctx, scn, split) if posthoc_holdout else None
    meta = {
        "project": "SolverMatch (extended search)", "solvermatch_version": __version__,
        "solvermatch_py_sha256": sha256_file(__file__), "execution_mode": ctx.mode, "command": ctx.command,
        "seed": ctx.seed, "n_seeds": n_seeds, "xgboost_device": xgb_device, "posthoc_holdout_requested": posthoc_holdout,
        "accelerator": gpu_info(),
        "environment": {"python": sys.version.split()[0], "platform": platform.platform(),
                        "logical_cpus": os.cpu_count(), "libraries": library_versions()},
        "wall_clock_seconds": {**{k: round(v, 3) for k, v in ctx.timer.records.items()},
                               "total_so_far": round(ctx.timer.total(), 3)},
    }
    write_json(ctx.out_dir / EXTENDED_DIR / "extended_run_metadata.json", meta)
    ctx.log(f"done in {ctx.timer.total():.1f} s wall-clock")
    return {"scenario": scn, "split": split, "extended": ext, "posthoc": post, "metadata": meta}


# --------------------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------------------
def _add_data_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR, help="download cache (default ./data_cache)")
    p.add_argument("--data-dir", default=None, help=f"folder with your own copy of the six {SCENARIO_ID} files "
                                                     "(also SOLVERMATCH_DATA_DIR); hashes are checked")
    p.add_argument("--offline", action="store_true", help="never touch the network; use the cache or --data-dir")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="solvermatch", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="full protocol: audit, split, develop, freeze, holdout, bundle, demo, figures")
    _add_data_args(r)
    r.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    r.add_argument("--seed", type=int, default=SEED)
    r.add_argument("--smoke", action="store_true", help="tiny model budget for a plumbing check (not for reporting)")
    r.add_argument("--no-figures", action="store_true")
    a = sub.add_parser("audit", help="fetch/parse the six files and write the audit summary only")
    _add_data_args(a)
    a.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    e = sub.add_parser("extend", help="OPT-IN: development-only search over more candidates (optional XGBoost on "
                                      "CPU/GPU), then an optional post-hoc second look at fold 10")
    _add_data_args(e)
    e.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="same folder as `run`; results go to <out-dir>/extended/")
    e.add_argument("--seed", type=int, default=SEED)
    e.add_argument("--n-seeds", type=int, default=EXTENDED_N_SEEDS, help="seeds averaged when ranking candidates")
    e.add_argument("--smoke", action="store_true", help="tiny model budget for a plumbing check (not for reporting)")
    e.add_argument("--with-xgboost", choices=("cpu", "cuda"), default=None,
                   help="also try XGBoost on this device (needs `pip install xgboost`; cuda needs a GPU runtime)")
    e.add_argument("--posthoc-holdout", action="store_true",
                   help="after the development search, take a labelled post-hoc second look at fold 10 "
                        "(requires the primary `run` outputs in --out-dir)")
    for name, hlp in (("recommend", "rank solvers for one instance from features only"),
                      ("reveal", "show recorded outcomes for an instance next to the recommendation")):
        s = sub.add_parser(name, help=hlp)
        _add_data_args(s)
        s.add_argument("--bundle", default=f"{DEFAULT_OUT_DIR}/selector_bundle.joblib")
        s.add_argument("--instance-id", help="an instance id from the scenario's feature file")
        if name == "recommend":
            s.add_argument("--features-json", help="JSON object {feature_name: value}")
            s.add_argument("--features-csv", help="CSV with a header row and one data row")
            s.add_argument("--out", help="also write the JSON result here")
        s.add_argument("--json", action="store_true", help="print JSON only")
    return ap


def _print_recommendation(rec: dict) -> None:
    print(f"recommended solver : {rec['recommended_solver']}" + ("  (SBS fallback: " + str(rec['fallback_reason']) + ")" if rec["used_fallback"] else ""))
    print(f"units              : {rec['units']}")
    for r in rec["ranking"]:
        pc = "n/a" if r["predicted_par10"] is None else f"{r['predicted_par10']:10.1f}"
        print(f"  {r['rank']}. {r['solver']:<20} predicted PAR10 {pc}")


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cmd_line = "python solvermatch.py " + " ".join(argv if argv is not None else sys.argv[1:])
    if args.cmd == "run":
        ctx = RunContext(Path(args.out_dir), Path(args.cache_dir), args.data_dir, args.seed, args.smoke,
                         args.offline, cmd_line)
        run_pipeline(ctx, figures=not args.no_figures)
        return 0
    if args.cmd == "audit":
        ctx = RunContext(Path(args.out_dir), Path(args.cache_dir), args.data_dir, offline=args.offline, command=cmd_line)
        stage_load(ctx)
        return 0
    if args.cmd == "extend":
        ctx = RunContext(Path(args.out_dir), Path(args.cache_dir), args.data_dir, args.seed, args.smoke,
                         args.offline, cmd_line)
        try:
            run_extended(ctx, args.n_seeds, args.with_xgboost, args.posthoc_holdout)
        except RuntimeError as exc:      # e.g. XGBoost on 'cuda' without a GPU, or a missing primary run
            print(f"error: {exc}", file=sys.stderr)
            return 2
        return 0
    selector = SolverSelector.load(args.bundle)
    if args.cmd == "recommend":
        if args.instance_id:
            row = load_feature_row(args.instance_id, args.cache_dir, args.data_dir, args.offline)
            rec = recommend_instance(selector, row, args.instance_id)
        elif args.features_json:
            rec = selector.recommend(json.loads(Path(args.features_json).read_text(encoding="utf-8")))
        elif args.features_csv:
            rec = selector.recommend(pd.read_csv(args.features_csv))
        else:
            print("give --instance-id, --features-json or --features-csv", file=sys.stderr)
            return 2
        if args.out:
            write_json(args.out, rec)
        print(json.dumps(_clean({k: v for k, v in rec.items() if k != "features"}), indent=2)) if args.json else _print_recommendation(rec)
        return 0
    if args.cmd == "reveal":
        if not args.instance_id:
            print("reveal needs --instance-id", file=sys.stderr)
            return 2
        row = load_feature_row(args.instance_id, args.cache_dir, args.data_dir, args.offline)
        rec = recommend_instance(selector, row, args.instance_id)
        scn, _ = load_scenario(args.cache_dir, args.data_dir, args.offline)
        rev = reveal_instance(scn, args.instance_id, rec)
        if args.json:
            print(json.dumps(_clean(rev), indent=2))
        else:
            print(f"instance : {rev['instance_id']}\nrecommended before reveal: {rev['recommended_solver']}")
            for r in rev["observed"]:
                pp = "" if r["predicted_par10"] is None else f"  predicted {r['predicted_par10']:9.1f}"
                print(f"  {r['solver']:<20} {r['status']:<8} {r['runtime_seconds']:8.2f} s  recorded PAR10 {r['recorded_par10_cost']:9.2f}{pp}")
            print("verdict  :", rev["verdict"])
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
