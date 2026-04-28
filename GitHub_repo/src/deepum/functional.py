"""Functional validation of DeepUM matches.

Tests whether matched units have similar tuning to behavioural variables
across sessions. The pipeline is trial-resolved: each trial has a mean
behaviour value and a mean firing rate, and tuning curves are built by
binning trials by behaviour and averaging firing rate per bin.

Lab-specific data loading (HDF5 schemas, trial structure, behaviour
variable lists) lives in your notebook. This module provides the
analysis primitives and group-level aggregations.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.stats import spearmanr


# ---------------------------------------------------------------------------
# Trial-level extraction
# ---------------------------------------------------------------------------
def trial_firing_rate(spike_times: np.ndarray,
                      trial_starts: np.ndarray,
                      trial_stops: np.ndarray,
                      t_offset_start: float = 0.0,
                      t_offset_stop: float = 0.0) -> np.ndarray:
    """Mean firing rate per trial. ``t_offset_start`` and ``t_offset_stop``
    shift the integration window relative to each trial's start/stop."""
    starts = np.asarray(trial_starts) + t_offset_start
    stops = np.asarray(trial_stops) + t_offset_stop
    durations = stops - starts
    out = np.zeros(len(starts))
    for i, (t0, t1, dur) in enumerate(zip(starts, stops, durations)):
        if dur <= 0:
            out[i] = np.nan
            continue
        out[i] = np.sum((spike_times >= t0) & (spike_times < t1)) / dur
    return out


def trial_behavior_mean(beh_time: np.ndarray,
                         beh_values: np.ndarray,
                         trial_starts: np.ndarray,
                         trial_stops: np.ndarray,
                         is_circular: bool = False) -> np.ndarray:
    """Mean behaviour value per trial. For circular variables, uses
    circular mean (treats values as degrees in [0, 360))."""
    starts = np.asarray(trial_starts)
    stops = np.asarray(trial_stops)
    out = np.full(len(starts), np.nan)
    for i, (t0, t1) in enumerate(zip(starts, stops)):
        mask = (beh_time >= t0) & (beh_time < t1)
        vals = beh_values[mask]
        vals = vals[~np.isnan(vals)]
        if len(vals) == 0:
            continue
        if is_circular:
            rad = np.deg2rad(vals)
            out[i] = np.rad2deg(np.arctan2(np.mean(np.sin(rad)), np.mean(np.cos(rad)))) % 360.0
        else:
            out[i] = float(np.mean(vals))
    return out


# ---------------------------------------------------------------------------
# Tuning curve + selectivity
# ---------------------------------------------------------------------------
def _bin_edges(trial_beh: np.ndarray, n_bins: int) -> np.ndarray:
    """Quantile-based bin edges over valid (non-NaN) trial values."""
    valid = trial_beh[~np.isnan(trial_beh)]
    if len(valid) < n_bins:
        return np.linspace(np.nanmin(trial_beh), np.nanmax(trial_beh), n_bins + 1)
    return np.quantile(valid, np.linspace(0, 1, n_bins + 1))


def compute_tuning_curve(trial_beh: np.ndarray,
                         trial_fr: np.ndarray,
                         n_bins: int = 16,
                         smooth_sigma: float = 1.5) -> tuple[np.ndarray, np.ndarray]:
    """Bin trials by behaviour, average firing rate per bin, smooth.
    Returns ``(tuning_curve, bin_centers)`` (NaN where bins were empty)."""
    edges = _bin_edges(trial_beh, n_bins)
    bin_idx = np.digitize(trial_beh, edges) - 1
    bin_idx = np.clip(bin_idx, 0, n_bins - 1)

    tc = np.full(n_bins, np.nan)
    for b in range(n_bins):
        mask = (bin_idx == b) & ~np.isnan(trial_fr)
        if mask.sum() > 0:
            tc[b] = np.nanmean(trial_fr[mask])

    # Smooth (skipping NaNs by interpolating)
    if smooth_sigma > 0 and np.sum(~np.isnan(tc)) >= 3:
        tc_smooth = tc.copy()
        nan_mask = np.isnan(tc_smooth)
        if nan_mask.any():
            x = np.arange(n_bins)
            tc_smooth[nan_mask] = np.interp(x[nan_mask], x[~nan_mask], tc_smooth[~nan_mask])
        tc_smooth = gaussian_filter1d(tc_smooth, smooth_sigma)
        tc_smooth[nan_mask] = np.nan
        tc = tc_smooth

    centers = 0.5 * (edges[:-1] + edges[1:])
    return tc, centers


def split_half_ceiling(trial_beh: np.ndarray,
                        trial_fr: np.ndarray,
                        n_bins: int = 16,
                        smooth_sigma: float = 1.5,
                        rng: np.random.Generator | None = None) -> float:
    """Split trials into two random halves, compute a tuning curve from each,
    return Spearman ρ between them. NaN if not enough valid trials."""
    rng = rng or np.random.default_rng(42)
    valid = ~np.isnan(trial_beh) & ~np.isnan(trial_fr)
    n = valid.sum()
    if n < 2 * n_bins:
        return float("nan")
    idx = np.where(valid)[0]
    rng.shuffle(idx)
    half = len(idx) // 2
    tc_a, _ = compute_tuning_curve(trial_beh[idx[:half]], trial_fr[idx[:half]], n_bins, smooth_sigma)
    tc_b, _ = compute_tuning_curve(trial_beh[idx[half:]], trial_fr[idx[half:]], n_bins, smooth_sigma)
    good = ~np.isnan(tc_a) & ~np.isnan(tc_b)
    if good.sum() < 4:
        return float("nan")
    rho, _ = spearmanr(tc_a[good], tc_b[good])
    return float(rho)


def cross_session_curve_similarity(tc_a: np.ndarray, centers_a: np.ndarray,
                                    tc_b: np.ndarray, centers_b: np.ndarray) -> float:
    """Spearman ρ between two tuning curves on a common centre grid.

    Resamples both curves onto the union of valid centres so the two are
    comparable even if their bin edges differ slightly. Returns NaN if too
    few overlapping valid bins."""
    good_a = ~np.isnan(tc_a)
    good_b = ~np.isnan(tc_b)
    if good_a.sum() < 4 or good_b.sum() < 4:
        return float("nan")

    lo = max(np.min(centers_a[good_a]), np.min(centers_b[good_b]))
    hi = min(np.max(centers_a[good_a]), np.max(centers_b[good_b]))
    if hi <= lo:
        return float("nan")
    grid = np.linspace(lo, hi, 16)
    interp_a = np.interp(grid, centers_a[good_a], tc_a[good_a])
    interp_b = np.interp(grid, centers_b[good_b], tc_b[good_b])
    rho, _ = spearmanr(interp_a, interp_b)
    return float(rho)


def selectivity_permutation_test(
    trial_beh: np.ndarray,
    trial_fr: np.ndarray,
    n_bins: int = 16,
    smooth_sigma: float = 1.5,
    n_perm: int = 500,
    rng: np.random.Generator | None = None,
) -> dict:
    """Permutation test for tuning. Test statistic = variance of the smoothed
    tuning curve. Returns a dict with::

        p_value          (proportion of shuffles ≥ observed variance)
        real_var         (observed variance)
        null_median      (median variance under shuffles)
        preferred_value  (bin centre of the tuning-curve peak)
    """
    rng = rng or np.random.default_rng(0)
    valid = ~np.isnan(trial_beh) & ~np.isnan(trial_fr)
    if valid.sum() < 2 * n_bins:
        return {"p_value": np.nan, "real_var": np.nan,
                "null_median": np.nan, "preferred_value": np.nan}

    tb = trial_beh[valid]
    tf = trial_fr[valid]
    tc, centers = compute_tuning_curve(tb, tf, n_bins, smooth_sigma)
    real_var = float(np.nanvar(tc))
    if not np.isfinite(real_var):
        return {"p_value": np.nan, "real_var": np.nan,
                "null_median": np.nan, "preferred_value": np.nan}

    null_vars = np.empty(n_perm)
    fr_perm = tf.copy()
    for i in range(n_perm):
        rng.shuffle(fr_perm)
        tc_p, _ = compute_tuning_curve(tb, fr_perm, n_bins, smooth_sigma)
        null_vars[i] = np.nanvar(tc_p)
    p = float(np.mean(null_vars >= real_var))
    null_med = float(np.median(null_vars))

    pref_idx = int(np.nanargmax(tc)) if np.any(~np.isnan(tc)) else 0
    return {"p_value": p, "real_var": real_var,
            "null_median": null_med, "preferred_value": float(centers[pref_idx])}


# ---------------------------------------------------------------------------
# Hierarchical bootstrap
# ---------------------------------------------------------------------------
def _resample_within_mice(values: np.ndarray, mice: np.ndarray,
                           rng: np.random.Generator) -> np.ndarray:
    """Resample mice with replacement, then resample values within each
    sampled mouse with replacement."""
    unique_mice = np.unique(mice)
    boot_mice = rng.choice(unique_mice, size=len(unique_mice), replace=True)
    chunks = []
    for m in boot_mice:
        m_vals = values[mice == m]
        if len(m_vals) > 0:
            chunks.append(rng.choice(m_vals, size=len(m_vals), replace=True))
    return np.concatenate(chunks) if chunks else np.array([np.nan])


def hier_bootstrap_one_sample(values: np.ndarray,
                               mice: np.ndarray,
                               n_boot: int = 2000,
                               rng: np.random.Generator | None = None) -> dict:
    """Hierarchical (mouse × pair) bootstrap testing whether the median of
    ``values`` differs from zero. Returns ``{median, ci_lo, ci_hi, p_value}``.

    The p-value is two-sided: proportion of bootstrap medians on the
    opposite side of zero from the observed median."""
    rng = rng or np.random.default_rng(42)
    values = np.asarray(values)
    mice = np.asarray(mice)
    obs = float(np.nanmedian(values))
    boot = np.empty(n_boot)
    for i in range(n_boot):
        boot[i] = np.nanmedian(_resample_within_mice(values, mice, rng))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    if obs >= 0:
        p = 2 * float(np.mean(boot <= 0))
    else:
        p = 2 * float(np.mean(boot >= 0))
    return {"median": obs, "ci_lo": float(lo), "ci_hi": float(hi),
            "p_value": min(p, 1.0)}


def hier_bootstrap_two_sample(vals_a: np.ndarray, mice_a: np.ndarray,
                               vals_b: np.ndarray, mice_b: np.ndarray,
                               n_boot: int = 2000,
                               rng: np.random.Generator | None = None) -> dict:
    """Hierarchical bootstrap testing whether the median of group A differs
    from group B. Returns ``{median_a, median_b, diff, ci_lo, ci_hi, p_value}``.

    The p-value is two-sided: proportion of bootstrap diffs on the opposite
    side of zero from the observed diff."""
    rng = rng or np.random.default_rng(42)
    obs_a = float(np.nanmedian(vals_a))
    obs_b = float(np.nanmedian(vals_b))
    obs_diff = obs_a - obs_b
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        ba = np.nanmedian(_resample_within_mice(np.asarray(vals_a), np.asarray(mice_a), rng))
        bb = np.nanmedian(_resample_within_mice(np.asarray(vals_b), np.asarray(mice_b), rng))
        diffs[i] = ba - bb
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    if obs_diff >= 0:
        p = 2 * float(np.mean(diffs <= 0))
    else:
        p = 2 * float(np.mean(diffs >= 0))
    return {"median_a": obs_a, "median_b": obs_b, "diff": obs_diff,
            "ci_lo": float(lo), "ci_hi": float(hi), "p_value": min(p, 1.0)}


# ---------------------------------------------------------------------------
# Group-level aggregations on a long per-pair DataFrame
# ---------------------------------------------------------------------------
def selectivity_transitions(per_pair_df: pd.DataFrame, vars_list: list[str]) -> pd.DataFrame:
    """For each variable, count matched pairs by selectivity transition:

    - ``both``:     selective in A *and* B
    - ``lost``:     selective in A only
    - ``gained``:   selective in B only
    - ``neither``:  selective in neither

    Expects ``is_shuffle``, ``var``, ``is_selective_a``, ``is_selective_b``
    columns. Returns a DataFrame with one row per variable."""
    matched = per_pair_df[~per_pair_df["is_shuffle"].astype(bool)]
    rows = []
    for v in vars_list:
        sub = matched[matched["var"] == v]
        sub = sub.dropna(subset=["is_selective_a", "is_selective_b"])
        if len(sub) == 0:
            continue
        a = sub["is_selective_a"].astype(bool)
        b = sub["is_selective_b"].astype(bool)
        rows.append({
            "var": v,
            "n_valid": int(len(sub)),
            "both": int((a & b).sum()),
            "lost": int((a & ~b).sum()),
            "gained": int((~a & b).sum()),
            "neither": int((~a & ~b).sum()),
        })
    return pd.DataFrame(rows)


def tuning_box_plot_data(per_pair_df: pd.DataFrame, vars_list: list[str]) -> dict:
    """Build the four-way comparison arrays per variable used in the tuning
    box plot::

        - ``ceiling``  : split-half ρ from sessions with both units selective
        - ``matched_both``  : cross-session ρ for both-selective matched pairs
        - ``matched_one``   : cross-session ρ for one-selective matched pairs
        - ``shuffled``      : cross-session ρ for both-selective shuffled pairs
        - ``pct_ceiling``   : 100 × median(matched_both) / median(ceiling)

    Returns a nested dict ``{var: {ceiling, matched_both, matched_one,
    shuffled, pct_ceiling}}``."""
    out = {}
    matched = per_pair_df[~per_pair_df["is_shuffle"].astype(bool)]
    shuf = per_pair_df[per_pair_df["is_shuffle"].astype(bool)]

    for v in vars_list:
        m_sub = matched[matched["var"] == v]
        s_sub = shuf[shuf["var"] == v]

        both_mask = m_sub["is_selective_a"].astype(bool) & m_sub["is_selective_b"].astype(bool)
        one_mask = m_sub["is_selective_a"].astype(bool) ^ m_sub["is_selective_b"].astype(bool)
        s_both_mask = s_sub["is_selective_a"].astype(bool) & s_sub["is_selective_b"].astype(bool)

        m_both = m_sub[both_mask]
        ceil = pd.concat([m_both["ceiling_a"], m_both["ceiling_b"]]).dropna().to_numpy()
        matched_both = m_both["cross_rho"].dropna().to_numpy()
        matched_one = m_sub[one_mask]["cross_rho"].dropna().to_numpy()
        shuffled = s_sub[s_both_mask]["cross_rho"].dropna().to_numpy()

        pct = (np.median(matched_both) / np.median(ceil) * 100
                if len(matched_both) and len(ceil) and np.median(ceil) != 0 else float("nan"))

        out[v] = {
            "ceiling": ceil,
            "matched_both": matched_both,
            "matched_one": matched_one,
            "shuffled": shuffled,
            "pct_ceiling": pct,
        }
    return out


def shape_vs_gain_spearman(per_pair_df: pd.DataFrame,
                            vars_list: list[str],
                            n_boot: int = 2000,
                            rng: np.random.Generator | None = None) -> pd.DataFrame:
    """For each variable, Spearman ρ between the shape-similarity score
    (``cross_rho``) and the absolute log-gain change
    (``|log2(real_var_b / real_var_a)|``), computed only over both-selective
    matched pairs. Bootstrapped 95% CI is added.

    Negative ρ means: larger gain change → less preserved tuning shape.
    Returns columns ``var, n, rho, ci_lo, ci_hi, p_value``."""
    rng = rng or np.random.default_rng(42)
    matched = per_pair_df[~per_pair_df["is_shuffle"].astype(bool)]
    rows = []
    for v in vars_list:
        sub = matched[(matched["var"] == v)
                      & (matched["is_selective_a"].astype(bool))
                      & (matched["is_selective_b"].astype(bool))]
        if len(sub) < 5:
            continue
        rv_a = sub["sel_a_rv"].to_numpy()
        rv_b = sub["sel_b_rv"].to_numpy()
        cross = sub["cross_rho"].to_numpy()
        valid = ~(np.isnan(rv_a) | np.isnan(rv_b) | np.isnan(cross)) & (rv_a > 0) & (rv_b > 0)
        if valid.sum() < 5:
            continue
        gain = np.abs(np.log2(rv_b[valid] / rv_a[valid]))
        shape = cross[valid]
        rho, p = spearmanr(shape, gain)
        boots = np.empty(n_boot)
        for i in range(n_boot):
            idx = rng.integers(0, len(shape), size=len(shape))
            boots[i], _ = spearmanr(shape[idx], gain[idx])
        lo, hi = np.percentile(boots, [2.5, 97.5])
        rows.append({"var": v, "n": int(valid.sum()),
                     "rho": float(rho), "ci_lo": float(lo), "ci_hi": float(hi),
                     "p_value": float(p)})
    return pd.DataFrame(rows)


def selectivity_strength_change(per_pair_df: pd.DataFrame,
                                 vars_list: list[str],
                                 n_boot: int = 2000,
                                 rng: np.random.Generator | None = None) -> pd.DataFrame:
    """For each variable, the median ``log2(real_var_b / real_var_a)`` across
    matched pairs (only where both ``rv`` values are positive), with
    hierarchical-bootstrap 95% CI and two-sided p-value testing median ≠ 0.

    Returns columns ``var, n, median, ci_lo, ci_hi, p_value``."""
    rng = rng or np.random.default_rng(42)
    matched = per_pair_df[~per_pair_df["is_shuffle"].astype(bool)]
    rows = []
    for v in vars_list:
        sub = matched[matched["var"] == v]
        rv_a = sub["sel_a_rv"].to_numpy()
        rv_b = sub["sel_b_rv"].to_numpy()
        valid = ~(np.isnan(rv_a) | np.isnan(rv_b)) & (rv_a > 0) & (rv_b > 0)
        if valid.sum() < 5:
            continue
        log_ratio = np.log2(rv_b[valid] / rv_a[valid])
        mice = sub["mouse"].to_numpy()[valid]
        boot = hier_bootstrap_one_sample(log_ratio, mice, n_boot=n_boot, rng=rng)
        rows.append({"var": v, "n": int(valid.sum()), **boot})
    return pd.DataFrame(rows)


def preferred_value_shift(per_pair_df: pd.DataFrame,
                           vars_list: list[str],
                           var_ranges: dict[str, float],
                           n_boot: int = 2000,
                           rng: np.random.Generator | None = None) -> pd.DataFrame:
    """For each variable, the median ``(pref_b - pref_a) / var_range`` across
    matched pairs, with hierarchical-bootstrap 95% CI and two-sided p-value.

    ``var_ranges`` is a ``{variable_name: range}`` mapping (e.g. degrees in
    [0, 360] for circular variables, or empirical ptp for others).

    Returns columns ``var, n, median, ci_lo, ci_hi, p_value`` (median is in
    fractions of the variable's range)."""
    rng = rng or np.random.default_rng(42)
    matched = per_pair_df[~per_pair_df["is_shuffle"].astype(bool)]
    rows = []
    for v in vars_list:
        sub = matched[matched["var"] == v]
        delta = (sub["sel_b_pref"].to_numpy() - sub["sel_a_pref"].to_numpy())
        valid = ~np.isnan(delta)
        if valid.sum() < 5 or v not in var_ranges:
            continue
        delta_norm = delta[valid] / var_ranges[v]
        mice = sub["mouse"].to_numpy()[valid]
        boot = hier_bootstrap_one_sample(delta_norm, mice, n_boot=n_boot, rng=rng)
        rows.append({"var": v, "n": int(valid.sum()), **boot})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# PSTH (peri-stimulus time histogram) for the temporal-fingerprint analysis
# ---------------------------------------------------------------------------
def compute_psth(
    spike_times: np.ndarray,
    trial_starts: np.ndarray,
    pre: float = 0.2,
    post: float = 0.5,
    bin_size: float = 0.02,
    smooth_sigma: float = 0.8,
) -> tuple[np.ndarray | None, np.ndarray, int]:
    """Z-scored PSTH aligned to ``trial_starts``.

    Each trial contributes a binned firing-rate trace from ``-pre`` to
    ``+post`` seconds. Z-scoring uses the pre-trial period as baseline.

    Returns ``(psth, time_axis, n_trials)``. ``psth`` is ``None`` if there
    are no trials."""
    bins = np.arange(-pre, post + bin_size / 2, bin_size)
    time_axis = 0.5 * (bins[:-1] + bins[1:])
    if len(trial_starts) == 0:
        return None, time_axis, 0
    rate_matrix = np.empty((len(trial_starts), len(bins) - 1))
    for i, t0 in enumerate(trial_starts):
        counts, _ = np.histogram(spike_times - t0, bins=bins)
        rate_matrix[i] = counts / bin_size
    baseline = rate_matrix[:, time_axis < 0]
    bl_mean = float(np.mean(baseline))
    bl_std = float(np.std(baseline))
    if bl_std > 0:
        rate_matrix = (rate_matrix - bl_mean) / bl_std
    else:
        rate_matrix = rate_matrix - bl_mean
    psth = rate_matrix.mean(axis=0)
    if smooth_sigma > 0:
        psth = gaussian_filter1d(psth, smooth_sigma)
    return psth, time_axis, rate_matrix.shape[0]


def psth_similarity(psth_a: np.ndarray | None, psth_b: np.ndarray | None) -> float:
    """Pearson r between two PSTHs. NaN if either is missing/flat or shapes
    mismatch."""
    if psth_a is None or psth_b is None or len(psth_a) != len(psth_b):
        return float("nan")
    if np.std(psth_a) == 0 or np.std(psth_b) == 0:
        return float("nan")
    return float(np.corrcoef(psth_a, psth_b)[0, 1])


def split_half_psth_ceiling(
    spike_times: np.ndarray,
    trial_starts: np.ndarray,
    pre: float = 0.2,
    post: float = 0.5,
    bin_size: float = 0.02,
    smooth_sigma: float = 0.8,
    rng: np.random.Generator | None = None,
) -> float:
    """Random half-trials → two PSTHs → Pearson r. NaN if too few trials."""
    rng = rng or np.random.default_rng(42)
    if len(trial_starts) < 4:
        return float("nan")
    idx = np.arange(len(trial_starts))
    rng.shuffle(idx)
    half = len(idx) // 2
    p1, _, _ = compute_psth(spike_times, trial_starts[idx[:half]], pre, post, bin_size, smooth_sigma)
    p2, _, _ = compute_psth(spike_times, trial_starts[idx[half:]], pre, post, bin_size, smooth_sigma)
    return psth_similarity(p1, p2)


# ---------------------------------------------------------------------------
# Spatial rate maps for the place-coding fingerprint analysis
# ---------------------------------------------------------------------------
def compute_spatial_rate_map(
    spike_times: np.ndarray,
    xy_time: np.ndarray,
    xy_pos: np.ndarray,
    n_bins: int = 20,
    smooth_sigma: float = 1.5,
    occupancy_min_s: float = 0.1,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """2-D firing-rate map (Hz) over the ``xy_pos`` extent.

    - ``xy_time``: ``(n_frames,)`` timestamps for each behaviour frame
    - ``xy_pos``: ``(n_frames, 2)`` ``(x, y)`` per frame
    - bins below ``occupancy_min_s`` seconds of dwell time are NaN

    Returns ``(rate_map, x_edges, y_edges)`` or ``(None, None, None)`` if
    insufficient data."""
    valid = ~np.any(np.isnan(xy_pos), axis=1)
    xy_time = np.asarray(xy_time)[valid]
    xy_pos = np.asarray(xy_pos)[valid]
    if len(xy_time) < 2:
        return None, None, None

    x_edges = np.linspace(np.min(xy_pos[:, 0]), np.max(xy_pos[:, 0]), n_bins + 1)
    y_edges = np.linspace(np.min(xy_pos[:, 1]), np.max(xy_pos[:, 1]), n_bins + 1)

    dt = float(np.median(np.diff(np.sort(xy_time))))
    occupancy, _, _ = np.histogram2d(xy_pos[:, 0], xy_pos[:, 1], bins=[x_edges, y_edges])
    occupancy = occupancy * dt  # frame counts → seconds

    in_range = (spike_times >= xy_time[0]) & (spike_times <= xy_time[-1])
    if not np.any(in_range):
        return None, x_edges, y_edges
    spike_x = np.interp(spike_times[in_range], xy_time, xy_pos[:, 0])
    spike_y = np.interp(spike_times[in_range], xy_time, xy_pos[:, 1])
    spike_map, _, _ = np.histogram2d(spike_x, spike_y, bins=[x_edges, y_edges])

    rate_map = np.full_like(occupancy, np.nan, dtype=float)
    has_dwell = occupancy > occupancy_min_s
    rate_map[has_dwell] = spike_map[has_dwell] / occupancy[has_dwell]

    if smooth_sigma > 0:
        rm = np.nan_to_num(rate_map, nan=0.0)
        rm = gaussian_filter(rm, smooth_sigma)
        rm[~has_dwell] = np.nan
        rate_map = rm

    return rate_map, x_edges, y_edges


def spatial_map_similarity(map_a: np.ndarray | None,
                            map_b: np.ndarray | None) -> float:
    """Pearson r between two flattened rate maps, ignoring bins where either
    map is NaN. NaN if too few overlapping bins or either map is flat."""
    if map_a is None or map_b is None:
        return float("nan")
    a = map_a.ravel()
    b = map_b.ravel()
    valid = ~(np.isnan(a) | np.isnan(b))
    if valid.sum() < 4 or np.std(a[valid]) == 0 or np.std(b[valid]) == 0:
        return float("nan")
    return float(np.corrcoef(a[valid], b[valid])[0, 1])


def split_half_spatial_ceiling(
    spike_times: np.ndarray,
    xy_time: np.ndarray,
    xy_pos: np.ndarray,
    n_bins: int = 20,
    smooth_sigma: float = 1.5,
    occupancy_min_s: float = 0.1,
) -> float:
    """Split the recording chronologically, build two rate maps, Pearson r."""
    if len(xy_time) < 200:
        return float("nan")
    half_t = float(np.asarray(xy_time)[len(xy_time) // 2])
    map_a, _, _ = compute_spatial_rate_map(
        spike_times[spike_times < half_t],
        np.asarray(xy_time)[: len(xy_time) // 2],
        np.asarray(xy_pos)[: len(xy_pos) // 2],
        n_bins, smooth_sigma, occupancy_min_s,
    )
    map_b, _, _ = compute_spatial_rate_map(
        spike_times[spike_times >= half_t],
        np.asarray(xy_time)[len(xy_time) // 2:],
        np.asarray(xy_pos)[len(xy_pos) // 2:],
        n_bins, smooth_sigma, occupancy_min_s,
    )
    return spatial_map_similarity(map_a, map_b)


# ---------------------------------------------------------------------------
# AUC helper (matches src/deepum/validation.compute_auc but kept local for
# convenience so this module is self-contained)
# ---------------------------------------------------------------------------
def auc(matched: np.ndarray, non_matched: np.ndarray) -> float:
    """Probability that a matched score ranks above a non-matched score
    (with ties counted as 0.5). NaN if either pool is too small."""
    matched = np.asarray(matched)
    non_matched = np.asarray(non_matched)
    matched = matched[~np.isnan(matched)]
    non_matched = non_matched[~np.isnan(non_matched)]
    if len(matched) < 2 or len(non_matched) < 5:
        return float("nan")
    return float(np.mean(matched[:, None] > non_matched[None, :])
                  + 0.5 * np.mean(matched[:, None] == non_matched[None, :]))
