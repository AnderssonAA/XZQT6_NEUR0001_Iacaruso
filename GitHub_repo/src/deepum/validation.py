"""Post-hoc validation analyses for saved DeepUM runs.

Each function takes a list of saved run directories (produced by
``run_deepum_for_pair`` / ``run_deepum_for_group``) and returns a dict or
DataFrame of summary statistics. Nothing in this module produces figures;
plot the returned arrays/DataFrames however you like.
"""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

NEIGHBOUR_UM = 50.0  # spatial cutoff for "neighbour" classification (UM paper convention)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def compute_auc(matched: np.ndarray, non_matched: np.ndarray) -> float:
    """AUC of how well ``matched`` scores rank above ``non_matched`` scores.
    Returns NaN if either pool is too small."""
    matched = np.asarray(matched)
    non_matched = np.asarray(non_matched)
    matched = matched[~np.isnan(matched)]
    non_matched = non_matched[~np.isnan(non_matched)]
    if len(matched) < 2 or len(non_matched) < 5:
        return float("nan")
    gt = np.mean(matched[:, None] > non_matched[None, :])
    eq = np.mean(matched[:, None] == non_matched[None, :])
    return float(gt + 0.5 * eq)


def _matched_mask_from_edges(edges_df: pd.DataFrame, n_units: int) -> np.ndarray:
    """Build an (n, n) boolean matched-mask from an edges DataFrame using its
    ``idx_A`` / ``idx_B`` columns."""
    mask = np.zeros((n_units, n_units), dtype=bool)
    if edges_df is None or len(edges_df) == 0:
        return mask
    for _, row in edges_df.iterrows():
        ia, ib = int(row["idx_A"]), int(row["idx_B"])
        mask[ia, ib] = True
        mask[ib, ia] = True
    return mask


def _session_id_array(session_switch: np.ndarray, n_units: int) -> np.ndarray:
    sid = np.zeros(n_units, dtype=int)
    for i in range(len(session_switch) - 1):
        sid[session_switch[i]:session_switch[i + 1]] = i
    return sid


# ---------------------------------------------------------------------------
# ISI correlation matrix (computed on demand from raw spike data)
# ---------------------------------------------------------------------------
def compute_isi_correlations(
    run_dir: Path,
    sessions: list[dict],
    *,
    n_bins: int = 50,
    min_spikes: int = 50,
    sample_rate: float = 30000.0,
) -> Path:
    """Compute the ``(n_units, n_units)`` ISI-fingerprint correlation matrix
    for one DeepUM run and save it to ``run_dir/results/isi_correlations.npy``.

    For each unit, build two log-spaced ISI histograms (first half vs second
    half of its spikes), then correlate every unit's first-half histogram
    against every unit's second-half histogram. Returns the output path.
    """
    run_dir = Path(run_dir)
    results_dir = run_dir / "results"
    out_path = results_dir / "isi_correlations.npy"

    orig_ids = np.load(results_dir / "original_ids.npy", allow_pickle=True).squeeze()
    session_id = np.load(results_dir / "session_id.npy").squeeze()
    session_switch = np.load(results_dir / "session_switch.npy").flatten()
    n_units = len(orig_ids)
    n_sess = len(session_switch) - 1
    assert len(sessions) == n_sess, f"Expected {n_sess} sessions, got {len(sessions)}"

    bins = np.logspace(np.log10(0.001), np.log10(5.0), n_bins + 1)
    isi_mat = np.zeros((n_bins, 2, n_units))

    idx = 0
    for sess_i in range(n_sess):
        sess = sessions[sess_i]
        st = sess.get("spike_times_path") or (Path(sess["ks_dir"]) / "spike_times.npy")
        sc = sess.get("spike_clusters_path") or (Path(sess["ks_dir"]) / "spike_clusters.npy")
        times = np.load(str(st)).flatten() / sample_rate
        clusters = np.load(str(sc)).flatten()

        sess_units = orig_ids[session_id == sess_i]
        for clusid in sess_units:
            spike_idx = np.where(clusters == int(clusid))[0]
            if spike_idx.size < min_spikes:
                idx += 1
                continue
            half1 = spike_idx[: len(spike_idx) // 2]
            half2 = spike_idx[len(spike_idx) // 2:]
            isi_mat[:, 0, idx], _ = np.histogram(np.diff(times[half1]), bins=bins)
            isi_mat[:, 1, idx], _ = np.histogram(np.diff(times[half2]), bins=bins)
            idx += 1

    A = isi_mat[:, 0, :].T  # (n_units, n_bins)
    B = isi_mat[:, 1, :].T
    corr = np.full((n_units, n_units), np.nan)
    for i in range(n_units):
        if np.std(A[i]) == 0:
            continue
        for j in range(n_units):
            if np.std(B[j]) == 0:
                continue
            corr[i, j] = np.corrcoef(A[i], B[j])[0, 1]

    results_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_path, corr)
    return out_path


# ---------------------------------------------------------------------------
# Cosine similarity distributions (Composite panel c)
# ---------------------------------------------------------------------------
def pool_similarity_distributions(run_dirs: list[Path]) -> dict:
    """Pool DeepUM cosine-similarity scores across runs into four buckets:

    - ``same_unit``: diagonal, within-session (split-half similarity)
    - ``neighbours``: off-diagonal, within-session, centroid distance < 50 µm
    - ``cross_matched``: cross-session pairs that are matched per cross_session_edges.csv
    - ``cross_non_matched``: cross-session pairs that are not matched

    Returns a dict of pooled arrays plus ``auc_within``
    (same_unit vs neighbours) and ``auc_across`` (cross_matched vs cross_non_matched).
    """
    pooled = {k: [] for k in ["same_unit", "neighbours", "cross_matched", "cross_non_matched"]}

    for run_dir in run_dirs:
        run_dir = Path(run_dir)
        results = run_dir / "results"
        sm = np.load(results / "sim_matrix.npy")
        ss = np.load(results / "session_switch.npy").flatten()
        centroid = np.load(results / "avg_centroid.npy")
        n = sm.shape[0]
        sid = _session_id_array(ss, n)
        sm_sym = (sm + sm.T) / 2

        x_pos = centroid[1, :, :].mean(axis=1)
        depth = centroid[2, :, :].mean(axis=1)
        spatial_dist = cdist(np.column_stack([x_pos, depth]), np.column_stack([x_pos, depth]))

        same_sess = sid[:, None] == sid[None, :]
        upper = np.triu(np.ones((n, n), dtype=bool), k=1)
        diag = np.eye(n, dtype=bool)
        cross = ~same_sess
        neighbour = spatial_dist < NEIGHBOUR_UM

        edges_path = run_dir / "matches" / "cross_session_edges.csv"
        edges = pd.read_csv(edges_path) if edges_path.exists() else pd.DataFrame()
        matched = _matched_mask_from_edges(edges, n)

        pooled["same_unit"].append(sm[diag & same_sess])
        pooled["neighbours"].append(sm_sym[upper & same_sess & ~diag & neighbour])
        pooled["cross_matched"].append(sm_sym[upper & cross & matched])
        pooled["cross_non_matched"].append(sm_sym[upper & cross & ~matched])

    out = {k: np.concatenate(v) if v else np.array([]) for k, v in pooled.items()}
    out["auc_within"] = compute_auc(out["same_unit"], out["neighbours"])
    out["auc_across"] = compute_auc(out["cross_matched"], out["cross_non_matched"])
    return out


# ---------------------------------------------------------------------------
# ISI correlation distributions (Composite panel d)
# ---------------------------------------------------------------------------
def pool_isi_distributions(run_dirs: list[Path]) -> dict:
    """Pool ISI-fingerprint correlations across runs into three buckets:

    - ``same_unit``: diagonal of the ISI matrix (split-half ISI correlation)
    - ``diff_within``: off-diagonal pairs within the same session
    - ``cross_matched``: cross-session matched pairs
    - ``cross_non_matched``: cross-session non-matched pairs

    Skips runs that don't have ``isi_correlations.npy`` saved. Returns a dict
    of pooled arrays plus AUCs.
    """
    pooled = {k: [] for k in ["same_unit", "diff_within", "cross_matched", "cross_non_matched"]}

    for run_dir in run_dirs:
        run_dir = Path(run_dir)
        isi_path = run_dir / "results" / "isi_correlations.npy"
        if not isi_path.exists():
            print(f"  skip {run_dir.name}: no isi_correlations.npy")
            continue

        isi = np.load(isi_path)
        ss = np.load(run_dir / "results" / "session_switch.npy").flatten()
        n = isi.shape[0]
        sid = _session_id_array(ss, n)
        isi_sym = (isi + isi.T) / 2
        same_sess = sid[:, None] == sid[None, :]
        upper = np.triu(np.ones((n, n), dtype=bool), k=1)
        diag = np.eye(n, dtype=bool)
        cross = ~same_sess

        edges_path = run_dir / "matches" / "cross_session_edges.csv"
        edges = pd.read_csv(edges_path) if edges_path.exists() else pd.DataFrame()
        matched = _matched_mask_from_edges(edges, n)

        same = isi[diag & same_sess]
        diff = isi_sym[upper & same_sess & ~diag]
        cm = isi_sym[upper & cross & matched]
        cn = isi_sym[upper & cross & ~matched]
        pooled["same_unit"].append(same[~np.isnan(same)])
        pooled["diff_within"].append(diff[~np.isnan(diff)])
        pooled["cross_matched"].append(cm[~np.isnan(cm)])
        pooled["cross_non_matched"].append(cn[~np.isnan(cn)])

    out = {k: np.concatenate(v) if v else np.array([]) for k, v in pooled.items()}
    out["auc_within"] = compute_auc(out["same_unit"], out["diff_within"])
    out["auc_across"] = compute_auc(out["cross_matched"], out["cross_non_matched"])
    return out


# ---------------------------------------------------------------------------
# Threshold sweep (Composite panels a-b)
# ---------------------------------------------------------------------------
def threshold_sweep(run_dirs: list[Path],
                    thresholds: tuple[float, ...] = (0.5, 0.75)) -> pd.DataFrame:
    """For each saved run × threshold, post-hoc filter ``cross_session_edges.csv``
    by ``P_match >= threshold`` and recompute proportion-matched and ISI AUC.

    Returns a long DataFrame with columns
    ``run_dir, threshold, n_edges, p_matched, isi_auc``. Use it to compare
    proportion matched and ISI AUC at different match thresholds.
    """
    rows = []
    for run_dir in run_dirs:
        run_dir = Path(run_dir)
        edges_path = run_dir / "matches" / "cross_session_edges.csv"
        run_info_path = run_dir / "run_info.json"
        if not edges_path.exists() or not run_info_path.exists():
            continue
        edges = pd.read_csv(edges_path)
        run_info = json.loads(run_info_path.read_text())
        n_units_total = sum(run_info.get("n_units_per_session", []) or [run_info.get("n_units_total", 0)])

        isi_path = run_dir / "results" / "isi_correlations.npy"
        ss_path = run_dir / "results" / "session_switch.npy"
        isi = np.load(isi_path) if isi_path.exists() else None
        if isi is not None and ss_path.exists():
            ss = np.load(ss_path).flatten()
            sid = _session_id_array(ss, isi.shape[0])
            isi_sym = (isi + isi.T) / 2
            n = isi.shape[0]
            upper = np.triu(np.ones((n, n), dtype=bool), k=1)
            cross = sid[:, None] != sid[None, :]
            cross_upper = upper & cross

        for thresh in thresholds:
            sub = edges[edges["P_match"] >= thresh]
            unique = set(sub["cluster_id_A"]).union(set(sub["cluster_id_B"]))
            p_matched = len(unique) / n_units_total if n_units_total > 0 else 0.0

            isi_auc = float("nan")
            if isi is not None and ss_path.exists() and len(sub) > 0:
                matched = _matched_mask_from_edges(sub, isi.shape[0])
                m = isi_sym[cross_upper & matched]
                nm = isi_sym[cross_upper & ~matched]
                isi_auc = compute_auc(m[~np.isnan(m)], nm[~np.isnan(nm)])

            rows.append({
                "run_dir": str(run_dir),
                "threshold": float(thresh),
                "n_edges": int(len(sub)),
                "p_matched": float(p_matched),
                "isi_auc": isi_auc,
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# DeepUM vs UnitMatch comparison (Figure 3)
# ---------------------------------------------------------------------------
def compare_to_unitmatch(run_pairs: list[dict]) -> pd.DataFrame:
    """For each ``(deepum_run_dir, um_run_dir, delta_days)`` triple, compute
    per-pair P(track) and per-pair ISI AUC for both pipelines.

    Each entry of ``run_pairs`` is a dict::

        {
            "deepum_run_dir": Path("..."),
            "um_run_dir":     Path("..."),
            "delta_days":     7,            # int
            "pair_id":        "optional",   # else taken from run_info.json
        }

    Returns a DataFrame with one row per pair, columns
    ``pair_id, delta_days, p_track_dum, p_track_um, dum_isi_auc, um_isi_auc``.
    ISI AUC columns are NaN when ``isi_correlations.npy`` is missing for the
    DeepUM run.
    """
    rows = []
    for spec in run_pairs:
        dum_dir = Path(spec["deepum_run_dir"])
        um_dir = Path(spec["um_run_dir"])
        delta_days = spec.get("delta_days")

        dum_info = json.loads((dum_dir / "run_info.json").read_text())
        pair_id = spec.get("pair_id") or dum_info.get("pair_id", dum_dir.name)
        n_per = dum_info.get("n_units_per_session", []) or [
            dum_info.get("n_units_a", 0), dum_info.get("n_units_b", 0)
        ]
        min_units = min(n_per) if n_per else 1

        dum_edges = pd.read_csv(dum_dir / "matches" / "cross_session_edges.csv")
        um_edges = pd.read_csv(um_dir / "matches" / "cross_session_edges.csv")

        p_track_dum = len(dum_edges) / min_units if min_units > 0 else 0.0
        p_track_um = len(um_edges) / min_units if min_units > 0 else 0.0

        # ISI AUC: requires DeepUM's isi_correlations.npy. Both pipelines'
        # matched/non-matched are computed against the same ISI matrix using
        # their respective edges.
        dum_isi_auc = um_isi_auc = float("nan")
        isi_path = dum_dir / "results" / "isi_correlations.npy"
        ss_path = dum_dir / "results" / "session_switch.npy"
        sid_path = dum_dir / "results" / "session_id.npy"
        oids_path = dum_dir / "results" / "original_ids.npy"

        if isi_path.exists() and ss_path.exists():
            isi = np.load(isi_path)
            ss = np.load(ss_path).flatten()
            n = isi.shape[0]
            sid = _session_id_array(ss, n)
            isi_sym = (isi + isi.T) / 2
            upper = np.triu(np.ones((n, n), dtype=bool), k=1)
            cross_upper = upper & (sid[:, None] != sid[None, :])

            dum_mask = _matched_mask_from_edges(dum_edges, n)
            m = isi_sym[cross_upper & dum_mask]
            nm = isi_sym[cross_upper & ~dum_mask]
            dum_isi_auc = compute_auc(m[~np.isnan(m)], nm[~np.isnan(nm)])

            # UM edges reference cluster IDs from the UM run, not DeepUM. Map
            # via (session_idx, cluster_id) → matrix index.
            session_id_arr = np.load(sid_path)
            orig_ids = np.load(oids_path, allow_pickle=True).squeeze()
            idx_lookup = {(int(session_id_arr[k]), str(orig_ids[k])): k for k in range(n)}
            um_mask = np.zeros((n, n), dtype=bool)
            for _, row in um_edges.iterrows():
                ca, cb = str(int(row["cluster_id_A"])), str(int(row["cluster_id_B"]))
                for sa in range(len(ss) - 1):
                    found = False
                    for sb in range(len(ss) - 1):
                        if sa == sb:
                            continue
                        if (sa, ca) in idx_lookup and (sb, cb) in idx_lookup:
                            ia, ib = idx_lookup[(sa, ca)], idx_lookup[(sb, cb)]
                            um_mask[ia, ib] = um_mask[ib, ia] = True
                            found = True
                            break
                    if found:
                        break
            mu = isi_sym[cross_upper & um_mask]
            nmu = isi_sym[cross_upper & ~um_mask]
            um_isi_auc = compute_auc(mu[~np.isnan(mu)], nmu[~np.isnan(nmu)])

        rows.append({
            "pair_id": pair_id,
            "delta_days": delta_days,
            "p_track_dum": p_track_dum,
            "p_track_um": p_track_um,
            "dum_isi_auc": dum_isi_auc,
            "um_isi_auc": um_isi_auc,
        })

    return pd.DataFrame(rows)


def bin_by_delta_days(
    comp_df: pd.DataFrame,
    bins: list[tuple[float, float]] = ((0, 2), (2, 5), (5, 10), (10, 20), (20, 50)),
) -> pd.DataFrame:
    """Bin a per-pair comparison table (output of ``compare_to_unitmatch``)
    by ``delta_days`` and return mean ± SEM per bin for both pipelines."""
    from scipy.stats import sem

    rows = []
    for lo, hi in bins:
        sub = comp_df[(comp_df["delta_days"] >= lo) & (comp_df["delta_days"] < hi)]
        if len(sub) == 0:
            continue
        rows.append({
            "delta_days_lo": lo,
            "delta_days_hi": hi,
            "delta_days_mean": float(sub["delta_days"].mean()),
            "n": int(len(sub)),
            "p_track_dum_mean": float(sub["p_track_dum"].mean()),
            "p_track_dum_sem": float(sem(sub["p_track_dum"])) if len(sub) > 1 else 0.0,
            "p_track_um_mean": float(sub["p_track_um"].mean()),
            "p_track_um_sem": float(sem(sub["p_track_um"])) if len(sub) > 1 else 0.0,
            "dum_isi_auc_mean": float(sub["dum_isi_auc"].dropna().mean()) if sub["dum_isi_auc"].notna().any() else float("nan"),
            "dum_isi_auc_sem": float(sem(sub["dum_isi_auc"].dropna())) if sub["dum_isi_auc"].notna().sum() > 1 else 0.0,
            "um_isi_auc_mean": float(sub["um_isi_auc"].dropna().mean()) if sub["um_isi_auc"].notna().any() else float("nan"),
            "um_isi_auc_sem": float(sem(sub["um_isi_auc"].dropna())) if sub["um_isi_auc"].notna().sum() > 1 else 0.0,
        })
    return pd.DataFrame(rows)
