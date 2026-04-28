"""Helpers for comparing UnitMatch direct vs SI runs across many session pairs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde


def load_run_pair(direct_run_dir: Path, si_run_dir: Path,
                  pair_id: str | None = None) -> dict:
    """Read both runs' ``run_info.json`` and ``cross_session_edges.csv`` and
    return a dict with everything the comparison figure needs for one pair."""
    direct_run_dir = Path(direct_run_dir)
    si_run_dir = Path(si_run_dir)

    with open(direct_run_dir / "run_info.json") as f:
        direct_info = json.load(f)
    with open(si_run_dir / "run_info.json") as f:
        si_info = json.load(f)

    direct_edges = pd.read_csv(direct_run_dir / "matches" / "cross_session_edges.csv")
    si_edges = pd.read_csv(si_run_dir / "matches" / "cross_session_edges.csv")

    return {
        "pair_id": pair_id or direct_info.get("pair_id", direct_run_dir.name),
        "direct_n_units_total": direct_info.get("n_units_a", 0) + direct_info.get("n_units_b", 0),
        "si_n_units_total": si_info.get("n_units_a", 0) + si_info.get("n_units_b", 0),
        "direct_edges": direct_edges,
        "si_edges": si_edges,
        "direct_results_dir": direct_run_dir / "results",
        "si_results_dir": si_run_dir / "results",
    }


def proportion_matched(edges: pd.DataFrame, n_units_total: int) -> float:
    """Fraction of total good units that appear in any cross-session match."""
    if edges is None or len(edges) == 0 or n_units_total <= 0:
        return 0.0
    unique = set(edges["cluster_id_A"]).union(set(edges["cluster_id_B"]))
    return len(unique) / n_units_total


def extract_within_session_scores(
    results_dir: Path,
    neighbour_um: float = 50.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract two pools of total-similarity (T) scores from one run:

    - **same-unit**: the diagonal of each within-session block of
      ``total_score.npy`` (CV0 vs CV1 for each unit)
    - **neighbour**: off-diagonal pairs whose centroids lie within
      ``neighbour_um`` µm of each other within the same session

    Returns ``(same_unit, neighbour)`` as 1-D arrays.
    """
    results_dir = Path(results_dir)
    total_score = np.load(results_dir / "total_score.npy")
    session_switch = np.load(results_dir / "session_switch.npy").flatten()
    avg_centroid = np.load(results_dir / "avg_centroid.npy")
    positions = avg_centroid[[1, 2], :, :].mean(axis=2).T  # (n_units, 2)

    same_chunks, neigh_chunks = [], []
    for sess_idx in range(len(session_switch) - 1):
        start, end = session_switch[sess_idx], session_switch[sess_idx + 1]
        block = total_score[start:end, start:end]
        same_chunks.append(np.diag(block))

        pos = positions[start:end, :]
        dist = np.sqrt(((pos[:, None, :] - pos[None, :, :]) ** 2).sum(axis=2))
        mask = (dist < neighbour_um) & (dist > 0)
        neigh_chunks.append(block[mask])

    same_unit = np.concatenate(same_chunks) if same_chunks else np.array([])
    neighbour = np.concatenate(neigh_chunks) if neigh_chunks else np.array([])
    return same_unit, neighbour


def find_crossing_point(
    same_unit: np.ndarray,
    neighbour: np.ndarray,
    x_range: tuple[float, float] = (0.0, 1.0),
    n_points: int = 500,
) -> float:
    """Find the T value where the KDEs of same-unit and neighbour scores
    cross. Returns NaN if either pool is too small or no crossing is found."""
    if len(same_unit) < 2 or len(neighbour) < 2:
        return float("nan")
    x = np.linspace(x_range[0], x_range[1], n_points)
    try:
        diff = (
            gaussian_kde(same_unit, bw_method="scott")(x)
            - gaussian_kde(neighbour, bw_method="scott")(x)
        )
        crossings = np.where(np.diff(np.sign(diff)))[0]
        if len(crossings):
            return float(x[crossings[len(crossings) // 2]])
    except Exception:
        pass
    return float("nan")
