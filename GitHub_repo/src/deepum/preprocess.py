"""Snippet preprocessing for DeepUnitMatch.

Each session's raw waveforms ``(n_time, n_channels, 2)`` are reduced to
``(60, 30, 2)`` HDF5 snippets via ``DeepUnitMatch.utils.param_fun.get_snippets``.
Snippets are cached per session under ``snippets_dir/processed_waveforms/<idx>/``
so subsequent runs (training, inference) can read them directly.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np

import UnitMatchPy.default_params as default_params
import UnitMatchPy.utils as util
from DeepUnitMatch.utils import param_fun

from ..io_helpers import link_session_dir


def _build_ks_dir(session: dict, tmp_parent: Path) -> str:
    """Build a Kilosort-style symlink dir for one session, return its path."""
    sess_tmp = Path(tmp_parent) / "ks_dir"
    link_session_dir(session, "session", "direct", sess_tmp, si_backup_dir=None)
    return str(sess_tmp)


def _raw_waveform_unit_ids(session: dict) -> list[int]:
    """Unit IDs implied by ``Unit<id>_RawSpikes.npy`` filenames in RawWaveforms."""
    for key in ("um_direct_dir", "ks_dir"):
        d = Path(str(session.get(key, "")))
        raw_wf = d / "RawWaveforms"
        if raw_wf.exists():
            files = [f for f in os.listdir(raw_wf) if f.endswith("_RawSpikes.npy")]
            return sorted(int(f.replace("Unit", "").replace("_RawSpikes.npy", "")) for f in files)
    return []


def _snippet_unit_ids(snippet_dir: Path) -> list[int]:
    if not snippet_dir.exists():
        return []
    files = [f for f in os.listdir(snippet_dir) if f.endswith("_RawSpikes.npy")]
    return sorted(int(f.replace("Unit", "").replace("_RawSpikes.npy", "")) for f in files)


def _snippets_stale(session: dict, snippet_dir: Path) -> bool:
    """True if the cached snippets for ``session`` no longer match its current
    RawWaveforms (e.g. units have been re-clustered)."""
    current = set(_raw_waveform_unit_ids(session))
    cached = set(_snippet_unit_ids(snippet_dir))
    if not current or not cached:
        return False  # can't determine; assume fine
    overlap = len(current & cached) / max(len(current), len(cached))
    return overlap < 0.5


def preprocess_sessions(sessions: list[dict], snippets_dir: Path) -> dict[str, int]:
    """Extract ``(60, 30, 2)`` snippets for each session, caching them under
    ``snippets_dir/processed_waveforms/<idx>/``.

    Returns a ``{session_id: idx}`` mapping (also written to
    ``snippets_dir/session_idx_map.json``), and used by the inference step
    to locate each session's snippets.
    """
    snippets_dir = Path(snippets_dir)
    proc_root = snippets_dir / "processed_waveforms"
    proc_root.mkdir(parents=True, exist_ok=True)

    session_idx_map: dict[str, int] = {}

    for idx, session in enumerate(sessions):
        sid = session["session_id"]
        out_dir = proc_root / str(idx)

        if out_dir.exists() and any(out_dir.iterdir()):
            if _snippets_stale(session, out_dir):
                print(f"[{idx:2d}] {sid[:50]} stale, regenerating")
                shutil.rmtree(out_dir)
            else:
                print(f"[{idx:2d}] {sid[:50]} cached ({len(list(out_dir.iterdir()))} snippets)")
                session_idx_map[sid] = idx
                continue

        print(f"[{idx:2d}] {sid[:50]} ...", end=" ")

        with tempfile.TemporaryDirectory(prefix=f"deepUM_{idx}_") as tmp:
            ks_dir = _build_ks_dir(session, tmp)

            param = default_params.get_default_param()
            param["KS_dirs"] = [ks_dir]
            wave_paths, unit_label_paths, channel_pos = util.paths_from_KS([ks_dir])
            param = util.get_probe_geometry(channel_pos[0], param)
            (waveform, session_id, _, _, good_units, param) = util.load_good_waveforms(
                wave_paths, unit_label_paths, param, good_units_only=True
            )

            if len(session_id) == 0:
                print("0 good units, skipping")
                out_dir.mkdir(exist_ok=True)
                session_idx_map[sid] = idx
                continue

            unit_ids = np.concatenate(good_units).squeeze()
            tmp_save = Path(tmp) / "snippets"
            param_fun.get_snippets(waveform, channel_pos, session_id,
                                    save_path=str(tmp_save), unit_ids=unit_ids)

            src = tmp_save / "processed_waveforms" / "0"
            if src.exists() and any(src.iterdir()):
                shutil.copytree(str(src), str(out_dir))
                print(f"{len(session_id)} units → {len(list(out_dir.iterdir()))} snippets")
            else:
                out_dir.mkdir(exist_ok=True)
                print("no snippets produced")

        session_idx_map[sid] = idx

    with open(snippets_dir / "session_idx_map.json", "w") as f:
        json.dump(session_idx_map, f, indent=2)

    total = sum(len(list((proc_root / str(i)).iterdir())) for i in range(len(sessions))
                 if (proc_root / str(i)).exists())
    print(f"\nPreprocessing complete: {total} total snippets across {len(sessions)} sessions")
    return session_idx_map
