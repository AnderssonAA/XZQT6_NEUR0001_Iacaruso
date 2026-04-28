"""File-finding helpers and KS-directory preparation for UnitMatch input."""

import hashlib
from datetime import datetime
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------
def safe_str(p: Path | None) -> str:
    return str(p) if p is not None else ""


def coerce_number(x):
    """Best-effort numeric coercion for json-friendly summaries."""
    if isinstance(x, (int, float, bool)) or x is None:
        return x
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, str):
        s = x.strip()
        try:
            if s.isdigit() or (s.startswith("-") and s[1:].isdigit()):
                return int(s)
        except Exception:
            pass
        try:
            return float(s)
        except Exception:
            return x
    return x


def clean_param_summary(param: dict) -> dict:
    """Compact, typed summary of key provenance params."""
    keys = [
        "spike_width", "peak_loc", "SpikeWidth", "PeakLoc",
        "n_channels", "n_units", "n_sessions",
        "n_expected_matches", "neighbour_dist", "channel_radius", "max_dist",
        "min_angle_dist", "smooth_prob", "stepsz", "units_per_shank_thrs",
        "no_shanks", "shank_dist",
    ]
    out = {}
    for k in keys:
        if k in param:
            out[k] = coerce_number(param[k])

    if "waveidx" in param:
        try:
            w = param["waveidx"]
            if isinstance(w, np.ndarray):
                w = w.tolist()
            out["waveidx_start"] = int(w[0]) if len(w) else None
            out["waveidx_end"] = int(w[-1]) if len(w) else None
            out["waveidx_len"] = int(len(w))
        except Exception:
            out["waveidx_start"] = None
            out["waveidx_end"] = None
            out["waveidx_len"] = None
    return out


# ---------------------------------------------------------------------------
# Run ID + output dir
# ---------------------------------------------------------------------------
def generate_run_id(pair_id: str, method: str) -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    short_hash = hashlib.md5(f"{pair_id}_{method}_{ts}".encode()).hexdigest()[:6]
    return f"{ts}_{short_hash}"


# ---------------------------------------------------------------------------
# File finders (resolve paths from a session_row dict)
# ---------------------------------------------------------------------------
def get_ks_style_dir(session_row: dict, method: str) -> Path:
    key = "um_direct_dir" if method == "direct" else "um_si_dir"
    return Path(session_row.get(key, ""))


def _find_in_session(session_row: dict, override_key: str, filename: str) -> Path | None:
    """Look up a file via an explicit override key first, then fall back to
    ``<ks_dir>/<filename>``. Returns ``None`` if nothing exists."""
    override = session_row.get(override_key, "")
    if override and Path(override).exists():
        return Path(override)
    ks_dir = session_row.get("ks_dir", "")
    if ks_dir:
        p = Path(ks_dir) / filename
        if p.exists():
            return p
    return None


def find_cluster_group_tsv(session_row: dict) -> Path | None:
    return _find_in_session(session_row, "cluster_group_path", "cluster_group.tsv")


def find_channel_positions(session_row: dict) -> Path | None:
    return _find_in_session(session_row, "channel_positions_path", "channel_positions.npy")


def find_spike_times(session_row: dict) -> Path | None:
    return _find_in_session(session_row, "spike_times_path", "spike_times.npy")


def find_spike_clusters(session_row: dict) -> Path | None:
    return _find_in_session(session_row, "spike_clusters_path", "spike_clusters.npy")


def find_channel_map(session_row: dict) -> Path | None:
    """channel_map.npy can live in ks_dir, um_direct_dir, or um_si_dir."""
    for key in ["ks_dir", "um_direct_dir", "um_si_dir"]:
        d = session_row.get(key, "")
        if d:
            p = Path(d) / "channel_map.npy"
            if p.exists():
                return p
    return None


def find_si_channel_positions_backup(session_row: dict, backup_dir: Path | None) -> Path | None:
    """Optional override: per-session channel_positions backup file (used when
    the SI channel_positions.npy on disk doesn't match the sparse waveform
    channel count). Pass backup_dir=None to disable."""
    if backup_dir is None:
        return None
    mouse = session_row.get("mouse", "")
    date = session_row.get("date", "")
    experiment = session_row.get("experiment", "")
    if not all([mouse, date, experiment]):
        return None
    backup_path = Path(backup_dir) / f"{mouse}__{date}__{experiment}__channel_positions.npy"
    return backup_path if backup_path.exists() else None


def collect_session_file_paths(session_row: dict) -> dict:
    """Resolve all per-session paths we want to record in run_info.json."""
    return {
        "cluster_group_path": safe_str(find_cluster_group_tsv(session_row)),
        "channel_positions_path": safe_str(find_channel_positions(session_row)),
        "channel_map_path": safe_str(find_channel_map(session_row)),
        "spike_times_path": safe_str(find_spike_times(session_row)),
        "spike_clusters_path": safe_str(find_spike_clusters(session_row)),
        "ks_dir": str(session_row.get("ks_dir", "")),
        "um_direct_dir": str(session_row.get("um_direct_dir", "")),
        "um_si_dir": str(session_row.get("um_si_dir", "")),
    }


# ---------------------------------------------------------------------------
# KS-directory preparation
# UnitMatch expects a Kilosort-style directory layout. We build temporary
# directories of symlinks pointing at the real files so we don't move data.
# ---------------------------------------------------------------------------
def _safe_symlink(target: Path | None, link_path: Path) -> None:
    """Create a symlink ``link_path -> target`` if both are valid and the link
    doesn't already exist. No-op if ``target`` is None."""
    if target is None or link_path.exists():
        return
    link_path.symlink_to(target)


def link_session_dir(sess: dict, sess_name: str, method: str, sess_tmp: Path,
                     si_backup_dir: Path | None) -> dict:
    """Build the symlink layout for one session and return its meta dict."""
    waveform_parent = get_ks_style_dir(sess, method)
    if not waveform_parent or not waveform_parent.exists():
        raise FileNotFoundError(f"Waveform dir not found for {sess_name}: {waveform_parent}")

    raw_wf_dir = waveform_parent / "RawWaveforms"
    if not raw_wf_dir.exists():
        raise FileNotFoundError(f"RawWaveforms not found: {raw_wf_dir}")

    cg_actual = find_cluster_group_tsv(sess)
    cp_actual = find_channel_positions(sess)
    cm_actual = find_channel_map(sess)
    st_actual = find_spike_times(sess)
    sc_actual = find_spike_clusters(sess)

    if not cg_actual:
        raise FileNotFoundError(f"cluster_group.tsv not found for {sess_name}")
    if not cp_actual:
        raise FileNotFoundError(f"channel_positions.npy not found for {sess_name}")

    # If the SI pipeline is being run and a backup channel_positions file is
    # available for this session, prefer the backup over the on-disk file.
    cp_to_use = cp_actual
    backup_path = None
    if method == "si":
        backup_path = find_si_channel_positions_backup(sess, si_backup_dir)
        if backup_path:
            cp_to_use = backup_path

    sess_tmp.mkdir(parents=True, exist_ok=True)
    _safe_symlink(raw_wf_dir,  sess_tmp / "RawWaveforms")
    _safe_symlink(cg_actual,   sess_tmp / "cluster_group.tsv")
    _safe_symlink(cp_to_use,   sess_tmp / "channel_positions.npy")
    _safe_symlink(cm_actual,   sess_tmp / "channel_map.npy")
    _safe_symlink(st_actual,   sess_tmp / "spike_times.npy")
    _safe_symlink(sc_actual,   sess_tmp / "spike_clusters.npy")

    return {
        "session_name": sess_name,
        "waveform_parent": str(waveform_parent),
        "raw_waveforms_dir": str(raw_wf_dir),
        "channel_positions_path_original": str(cp_actual),
        "channel_positions_path_used": str(cp_to_use),
        "used_si_channel_positions_backup": backup_path is not None,
        "si_channel_positions_backup_path": str(backup_path) if backup_path else "",
        "cluster_group_path_used": str(cg_actual),
        "channel_map_path_used": str(cm_actual) if cm_actual else "",
        "spike_times_path_used": str(st_actual) if st_actual else "",
        "spike_clusters_path_used": str(sc_actual) if sc_actual else "",
    }


def prepare_ks_dirs_for_um(session_change: dict, session_disappear: dict,
                           method: str, tmp_dir: Path,
                           si_backup_dir: Path | None = None):
    """Prepare two KS-style symlink dirs for a session pair."""
    ks_dirs, ks_meta = [], []
    for i, (sess, sess_name) in enumerate([(session_change, "change"),
                                            (session_disappear, "disappear")]):
        sess_tmp = tmp_dir / f"session_{i}_{sess_name}"
        meta = link_session_dir(sess, sess_name, method, sess_tmp, si_backup_dir)
        ks_dirs.append(str(sess_tmp))
        ks_meta.append(meta)
    return ks_dirs, ks_meta


def prepare_ks_dirs_for_group(sessions: list[dict], method: str, tmp_dir: Path,
                              si_backup_dir: Path | None = None):
    """Prepare KS-style symlink dirs for an N-session group."""
    ks_dirs, ks_meta = [], []
    for i, sess in enumerate(sessions):
        sess_name = f"session_{i}"
        sess_tmp = tmp_dir / f"session_{i}"
        meta = link_session_dir(sess, sess_name, method, sess_tmp, si_backup_dir)
        if "session_id" in sess:
            meta["session_id"] = sess["session_id"]
        ks_dirs.append(str(sess_tmp))
        ks_meta.append(meta)
    return ks_dirs, ks_meta
