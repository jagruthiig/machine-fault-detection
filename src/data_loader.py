"""
src/data_loader.py
==================
Utilities for loading and segmenting CWRU bearing-fault vibration data.

Responsibilities
----------------
- Parse MATLAB .mat files and extract the drive-end acceleration signal.
- Derive fault labels and load conditions from CWRU file-naming conventions.
- Segment a continuous 1-D signal into fixed-length, optionally overlapping
  windows — each window becomes one training example.
- Build a master catalogue DataFrame that lists every (file, label, load,
  window_count) combination so the downstream split step can operate at the
  file level and avoid temporal leakage.

Notes
-----
- The primary accelerometer channel is 'DE_time' (drive-end bearing),
  sampled at 12 kHz for standard CWRU files.
- Two naming conventions are supported automatically:

  Descriptive names (original convention):
    Normal_0.mat      → healthy, 0 HP load
    IR007_0.mat       → inner-race fault, 0.007 in, 0 HP load
    OR007@6_0.mat     → outer-race fault, 0.007 in, 6-o'clock position
    B007_0.mat        → ball fault, 0.007 in, 0 HP load

  Numeric CWRU IDs (as downloaded from the website):
    97.mat / 98.mat / 99.mat / 100.mat  → Normal (loads 0-3)
    105-108.mat                          → Inner Race 0.007" (loads 0-3)
    118-121.mat                          → Ball 0.007" (loads 0-3)
    130-133.mat                          → Outer Race 0.007" @6:00 (loads 0-3)
    169-172.mat                          → Inner Race 0.014" (loads 0-3)
    185-188.mat                          → Ball 0.014" (loads 0-3)
    197-200.mat                          → Outer Race 0.014" @6:00 (loads 0-3)
    209-212.mat                          → Inner Race 0.021" (loads 0-3)
    222-225.mat                          → Ball 0.021" (loads 0-3)
    234-237.mat                          → Outer Race 0.021" @6:00 (loads 0-3)
"""

import pathlib
import re

import numpy as np
import pandas as pd
from scipy.io import loadmat

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: Drive-end accelerometer variable name in CWRU .mat files.
DE_TIME_KEY = "DE_time"

#: Default window size in samples (at 12 kHz ≈ 85 ms).
DEFAULT_WINDOW_SIZE = 1024

#: Default fractional overlap between consecutive windows.
DEFAULT_OVERLAP = 0.5

#: Nominal sampling frequency for standard CWRU 12 kHz files.
SAMPLING_FREQ_HZ = 12_000

#: Map from CWRU fault-code prefix to human-readable label.
FAULT_LABEL_MAP = {
    "Normal": "Normal",
    "IR":     "Inner Race",
    "OR":     "Outer Race",
    "B":      "Ball",
}

# Regex that covers all CWRU descriptive filename variants:
#   Normal_0, IR007_0, OR007@6_0, OR007@3_2, B014_1, IR021_3 …
_FILENAME_RE = re.compile(
    r"^(?P<code>Normal|IR|OR|B)"        # fault code prefix
    r"(?P<sev>\d{3})?"                  # optional 3-digit severity (007/014/021)
    r"(?:@\d)?"                         # optional position for OR faults
    r"_(?P<load>[0-3])"                 # load condition (0–3 HP)
    r"(?:\.mat)?$",                     # optional extension
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# CWRU numeric file ID → (label, fault_type, severity_in, load_hp)
# ---------------------------------------------------------------------------
# These IDs are the filenames used on the CWRU Bearing Data Center website.
# Source: https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data
#
# Format: "stem": (label, fault_type, severity_in, load_hp)
#   severity_in = None for Normal files
_CWRU_ID_MAP: dict[str, tuple] = {
    # ── Normal baseline ────────────────────────────────────────────────────
    "97":  ("Normal",     "Normal", None,  0),
    "98":  ("Normal",     "Normal", None,  1),
    "99":  ("Normal",     "Normal", None,  2),
    "100": ("Normal",     "Normal", None,  3),
    # ── Inner Race 0.007" ──────────────────────────────────────────────────
    "105": ("Inner Race", "IR",     0.007, 0),
    "106": ("Inner Race", "IR",     0.007, 1),
    "107": ("Inner Race", "IR",     0.007, 2),
    "108": ("Inner Race", "IR",     0.007, 3),
    # ── Ball 0.007" ────────────────────────────────────────────────────────
    "118": ("Ball",       "B",      0.007, 0),
    "119": ("Ball",       "B",      0.007, 1),
    "120": ("Ball",       "B",      0.007, 2),
    "121": ("Ball",       "B",      0.007, 3),
    # ── Outer Race 0.007" @6:00 ───────────────────────────────────────────
    "130": ("Outer Race", "OR",     0.007, 0),
    "131": ("Outer Race", "OR",     0.007, 1),
    "132": ("Outer Race", "OR",     0.007, 2),
    "133": ("Outer Race", "OR",     0.007, 3),
    # ── Inner Race 0.014" ──────────────────────────────────────────────────
    "169": ("Inner Race", "IR",     0.014, 0),
    "170": ("Inner Race", "IR",     0.014, 1),
    "171": ("Inner Race", "IR",     0.014, 2),
    "172": ("Inner Race", "IR",     0.014, 3),
    # ── Ball 0.014" ────────────────────────────────────────────────────────
    "185": ("Ball",       "B",      0.014, 0),
    "186": ("Ball",       "B",      0.014, 1),
    "187": ("Ball",       "B",      0.014, 2),
    "188": ("Ball",       "B",      0.014, 3),
    # ── Outer Race 0.014" @6:00 ───────────────────────────────────────────
    "197": ("Outer Race", "OR",     0.014, 0),
    "198": ("Outer Race", "OR",     0.014, 1),
    "199": ("Outer Race", "OR",     0.014, 2),
    "200": ("Outer Race", "OR",     0.014, 3),
    # ── Inner Race 0.021" ──────────────────────────────────────────────────
    "209": ("Inner Race", "IR",     0.021, 0),
    "210": ("Inner Race", "IR",     0.021, 1),
    "211": ("Inner Race", "IR",     0.021, 2),
    "212": ("Inner Race", "IR",     0.021, 3),
    # ── Ball 0.021" ────────────────────────────────────────────────────────
    "222": ("Ball",       "B",      0.021, 0),
    "223": ("Ball",       "B",      0.021, 1),
    "224": ("Ball",       "B",      0.021, 2),
    "225": ("Ball",       "B",      0.021, 3),
    # ── Outer Race 0.021" @6:00 ───────────────────────────────────────────
    "234": ("Outer Race", "OR",     0.021, 0),
    "235": ("Outer Race", "OR",     0.021, 1),
    "236": ("Outer Race", "OR",     0.021, 2),
    "237": ("Outer Race", "OR",     0.021, 3),
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_mat_file(path: str) -> dict:
    """Load a CWRU .mat file and return its variable dictionary.

    Parameters
    ----------
    path : str
        Path to the ``.mat`` file.

    Returns
    -------
    dict
        Variable dictionary from ``scipy.io.loadmat``.
        Private MATLAB keys (starting with ``__``) are filtered out.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    """
    p = pathlib.Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {p}")
    raw = loadmat(str(p))
    # Filter out MATLAB metadata keys
    return {k: v for k, v in raw.items() if not k.startswith("__")}


def extract_signal(mat_dict: dict, key: str = DE_TIME_KEY) -> np.ndarray:
    """Extract and flatten the 1-D drive-end acceleration array from a mat dict.

    CWRU .mat files use variable names like ``X097_DE_time`` rather than the
    plain ``DE_time``.  This function first tries an exact match, then falls
    back to finding any key whose name **ends with** the requested suffix
    (case-insensitive), e.g. ``DE_time`` will match ``X097_DE_time``.

    Parameters
    ----------
    mat_dict : dict
        Output of :func:`load_mat_file`.
    key : str
        Variable name suffix to extract.  Defaults to ``'DE_time'``.

    Returns
    -------
    np.ndarray
        1-D float64 array of acceleration values.

    Raises
    ------
    KeyError
        If no matching key is found.  A helpful message lists available keys.
    """
    available = [k for k in mat_dict if not k.startswith("__")]

    # 1. Exact match
    if key in mat_dict:
        return mat_dict[key].flatten().astype(np.float64)

    # 2. Case-insensitive suffix match — handles X097_DE_time, X118_DE_time …
    key_lower = key.lower()
    for k in available:
        if k.lower().endswith(key_lower):
            return mat_dict[k].flatten().astype(np.float64)

    raise KeyError(
        f"No key ending with '{key}' found in mat file. "
        f"Available keys: {available}"
    )


def parse_filename(filename: str) -> dict:
    """Derive fault metadata from a CWRU .mat filename.

    Supports two naming conventions:

    1. **Descriptive** (original project convention):
       ``Normal_0.mat``, ``IR007_0.mat``, ``OR007@6_0.mat``, ``B014_1.mat``

    2. **Numeric CWRU IDs** (as downloaded from the CWRU website):
       ``97.mat``, ``105.mat``, ``130.mat``, etc.

    Parameters
    ----------
    filename : str
        Bare filename or full path.  The ``.mat`` extension is optional.

    Returns
    -------
    dict
        ``fault_type``        — str code, e.g. ``'IR'``
        ``fault_severity_in`` — float severity in inches, or ``None`` for Normal
        ``load_hp``           — int (0, 1, 2, or 3)
        ``label``             — human-readable str, e.g. ``'Inner Race'``

    Raises
    ------
    ValueError
        If the filename matches neither convention.
    """
    stem = pathlib.Path(filename).stem  # strip path and extension

    # ── Convention 2: pure-numeric stem (e.g. "97", "105") ─────────────────
    if stem.isdigit():
        if stem not in _CWRU_ID_MAP:
            raise ValueError(
                f"Numeric CWRU file ID '{stem}' is not in the known ID table. "
                f"Known IDs: {sorted(_CWRU_ID_MAP.keys(), key=int)}"
            )
        label, fault_type, severity, load_hp = _CWRU_ID_MAP[stem]
        return {
            "fault_type":        fault_type,
            "fault_severity_in": severity,
            "load_hp":           load_hp,
            "label":             label,
        }

    # ── Convention 1: descriptive name (e.g. "IR007_0") ────────────────────
    m = _FILENAME_RE.match(stem)
    if m is None:
        raise ValueError(
            f"Cannot parse CWRU filename '{filename}'. "
            "Expected descriptive pattern (Normal_N, IR007_N, OR007@6_N, B014_N) "
            "or numeric CWRU ID (97, 105, 130, …)."
        )
    code = m.group("code")
    code_key = "Normal" if code.lower() == "normal" else code.upper()

    sev_str = m.group("sev")
    severity = int(sev_str) / 1000.0 if sev_str else None  # "007" → 0.007

    load_hp = int(m.group("load"))
    label = FAULT_LABEL_MAP.get(code_key, code_key)

    return {
        "fault_type":        code_key,
        "fault_severity_in": severity,
        "load_hp":           load_hp,
        "label":             label,
    }


def segment_signal(
    signal: np.ndarray,
    window_size: int = DEFAULT_WINDOW_SIZE,
    overlap: float = DEFAULT_OVERLAP,
) -> np.ndarray:
    """Slice a 1-D signal into overlapping fixed-length windows.

    Parameters
    ----------
    signal : np.ndarray
        1-D acceleration signal.
    window_size : int
        Number of samples per window.
    overlap : float
        Fractional overlap in [0, 1).  0.5 = 50 % overlap.

    Returns
    -------
    np.ndarray
        2-D array of shape ``(n_windows, window_size)``.

    Notes
    -----
    The step size (hop) is ``window_size * (1 - overlap)``.
    Any trailing samples that do not fill a complete window are discarded.
    """
    if not 0.0 <= overlap < 1.0:
        raise ValueError(f"overlap must be in [0, 1), got {overlap}")

    step = int(window_size * (1.0 - overlap))
    n_windows = (len(signal) - window_size) // step + 1

    # Use stride tricks for zero-copy view (read-only but fast)
    shape   = (n_windows, window_size)
    strides = (signal.strides[0] * step, signal.strides[0])
    windows = np.lib.stride_tricks.as_strided(signal, shape=shape, strides=strides)

    # Return a writable copy so callers can modify without surprising aliasing
    return windows.copy()


def build_catalogue(
    data_dir: str,
    window_size: int = DEFAULT_WINDOW_SIZE,
    overlap: float = DEFAULT_OVERLAP,
) -> pd.DataFrame:
    """Scan *data_dir* for .mat files and return a file-level catalogue.

    Parameters
    ----------
    data_dir : str
        Directory containing CWRU ``.mat`` files.
    window_size : int
        Used to estimate ``n_windows`` per file.
    overlap : float
        Used to estimate ``n_windows`` per file.

    Returns
    -------
    pd.DataFrame
        Columns: ``filename``, ``fault_type``, ``fault_severity_in``,
        ``load_hp``, ``label``, ``n_samples``, ``n_windows``.
        Sorted by ``label`` then ``load_hp``.
    """
    data_dir = pathlib.Path(data_dir)
    mat_files = sorted(data_dir.glob("*.mat"))
    if not mat_files:
        raise FileNotFoundError(f"No .mat files found in '{data_dir}'.")

    rows = []
    step = int(window_size * (1.0 - overlap))

    for mat_path in mat_files:
        try:
            meta = parse_filename(mat_path.name)
        except ValueError:
            # Skip files that don't match CWRU naming
            continue

        try:
            mat = load_mat_file(str(mat_path))
            signal = extract_signal(mat)
            n_samples = len(signal)
        except Exception:
            n_samples = 0

        n_windows = max(0, (n_samples - window_size) // step + 1)

        rows.append({
            "filename":          mat_path.name,
            "fault_type":        meta["fault_type"],
            "fault_severity_in": meta["fault_severity_in"],
            "load_hp":           meta["load_hp"],
            "label":             meta["label"],
            "n_samples":         n_samples,
            "n_windows":         n_windows,
        })

    df = pd.DataFrame(rows)
    return df.sort_values(["label", "load_hp"]).reset_index(drop=True)


def load_all_windows(
    data_dir: str,
    window_size: int = DEFAULT_WINDOW_SIZE,
    overlap: float = DEFAULT_OVERLAP,
) -> tuple:
    """Load every .mat file in *data_dir* and return windowed arrays.

    Parameters
    ----------
    data_dir : str
        Directory containing CWRU ``.mat`` files.
    window_size : int
        Samples per window.
    overlap : float
        Fractional window overlap.

    Returns
    -------
    tuple
        ``(windows, labels, metadata)`` where

        - ``windows``  — ``np.ndarray`` of shape ``(total_windows, window_size)``
        - ``labels``   — ``np.ndarray`` of str, length ``total_windows``
        - ``metadata`` — ``pd.DataFrame`` with columns
          ``source_file``, ``window_idx``, ``fault_type``,
          ``fault_severity_in``, ``load_hp``, ``label``
    """
    data_dir = pathlib.Path(data_dir)
    mat_files = sorted(data_dir.glob("*.mat"))

    all_windows: list[np.ndarray] = []
    all_labels:  list[str]        = []
    meta_rows:   list[dict]       = []

    for mat_path in mat_files:
        try:
            meta = parse_filename(mat_path.name)
        except ValueError:
            continue

        mat    = load_mat_file(str(mat_path))
        signal = extract_signal(mat)
        wins   = segment_signal(signal, window_size=window_size, overlap=overlap)

        all_windows.append(wins)
        all_labels.extend([meta["label"]] * len(wins))

        for idx in range(len(wins)):
            meta_rows.append({
                "source_file":       mat_path.name,
                "window_idx":        idx,
                "fault_type":        meta["fault_type"],
                "fault_severity_in": meta["fault_severity_in"],
                "load_hp":           meta["load_hp"],
                "label":             meta["label"],
            })

    if not all_windows:
        raise FileNotFoundError(f"No usable .mat files found in '{data_dir}'.")

    windows  = np.vstack(all_windows)
    labels   = np.array(all_labels)
    metadata = pd.DataFrame(meta_rows)

    return windows, labels, metadata
