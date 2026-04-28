"""UnitMatch runner.

Three entry points:
- ``run_unitmatch_for_pair``: run UnitMatch on a single session pair
- ``run_unitmatch_for_group``: run UnitMatch on N sessions (multi-session group)
- ``extract_cross_session_edges``: read a saved run and emit a tidy
  ``cross_session_edges.csv`` (one row per cross-session unit pair, UID-based)
"""

from __future__ import annotations

import json
import pickle
import shutil
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import UnitMatchPy.assign_unique_id as aid
import UnitMatchPy.bayes_functions as bf
import UnitMatchPy.default_params as default_params
import UnitMatchPy.overlord as ov
import UnitMatchPy.save_utils as su
import UnitMatchPy.utils as util

from .io_helpers import (
    clean_param_summary,
    coerce_number,
    collect_session_file_paths,
    generate_run_id,
    prepare_ks_dirs_for_group,
    prepare_ks_dirs_for_um,
)


# ---------------------------------------------------------------------------
# Within-unit waveform stability proxy
# ---------------------------------------------------------------------------
def _compute_split_half_stability(avg_waveform: np.ndarray, max_site: np.ndarray) -> np.ndarray | None:
    """Per-unit cosine similarity between early and late halves of the
    average waveform on the unit's max-amplitude channel. Returns NaNs
    where the input shapes are unexpected."""
    try:
        n_units = avg_waveform.shape[0]
        stab = np.full((n_units,), np.nan, dtype=float)

        wf = avg_waveform
        if wf.ndim != 3:
            return stab
        # Coerce to (n_units, n_time, n_channels). Time axis is usually the
        # smaller of the two non-unit axes (~60-100) vs channels (~384).
        if wf.shape[1] > wf.shape[2]:
            wf = np.transpose(wf, (0, 2, 1))

        if max_site.ndim == 2 and max_site.shape[1] >= 2:
            chan_idx = max_site[:, 1].astype(int)
        else:
            chan_idx = np.zeros((n_units,), dtype=int)

        T = wf.shape[1]
        mid = T // 2
        for u in range(n_units):
            c = max(0, min(int(chan_idx[u]), wf.shape[2] - 1))
            w1 = wf[u, :mid, c].astype(float)
            w2 = wf[u, mid:, c].astype(float)
            if w1.size < 3 or w2.size < 3:
                continue
            w1 = w1 - np.mean(w1)
            w2 = w2 - np.mean(w2)
            denom = np.linalg.norm(w1) * np.linalg.norm(w2)
            if denom <= 0:
                continue
            stab[u] = float(np.dot(w1, w2) / denom)
        return stab
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Helpers shared between pair- and group-runners
# ---------------------------------------------------------------------------
def _detect_spike_width(raw_waveforms_dir: Path) -> int | None:
    """Read one ``*RawSpikes*.npy`` from a ``RawWaveforms/`` directory and
    return its first-axis length (the spike width in samples)."""
    raw_waveforms_dir = Path(raw_waveforms_dir)
    if not raw_waveforms_dir.exists():
        return None
    wf_files = (list(raw_waveforms_dir.glob("*RawSpikes*.npy"))
                + list(raw_waveforms_dir.glob("*rawspikes*.npy")))
    if not wf_files:
        return None
    return int(np.load(wf_files[0], mmap_mode="r").shape[0])


def _set_spike_width_params(param: dict, spike_width: int) -> None:
    """The UnitMatchPy library reads lowercase ``spike_width`` / ``peak_loc``
    keys, NOT the CamelCase variants. Setting only CamelCase silently falls
    back to the library's hardcoded 23-sample window."""
    param["spike_width"] = spike_width
    param["peak_loc"] = spike_width // 2
    half_window = 15
    peak = spike_width // 2
    param["waveidx"] = np.arange(
        max(0, peak - half_window),
        min(spike_width, peak + half_window),
    )


def _crop_si_to_direct_width(waveform: np.ndarray, param: dict, target: int) -> tuple[np.ndarray, dict, int | None, int | None]:
    """In-memory crop of SI waveforms to match the direct pipeline's spike width.
    No files on disk are touched. Returns (waveform, param, crop_start, crop_end)
    where the crop bounds are ``None`` if the crop was skipped."""
    actual_width = param["spike_width"]
    if target == actual_width:
        return waveform, param, None, None

    old_peak = param["peak_loc"]
    half = target // 2
    crop_start = max(0, old_peak - half)
    crop_end = crop_start + target
    if crop_end > actual_width:
        crop_end = actual_width
        crop_start = max(0, crop_end - target)
    if (crop_end - crop_start) != target:
        print(f"    Warning: SI crop skipped, could not fit {target} samples within {actual_width}")
        return waveform, param, None, None

    waveform = waveform[:, crop_start:crop_end, :, :]
    new_peak = int(np.clip(old_peak - crop_start, 8, target - 15))
    param["spike_width"] = target
    param["peak_loc"] = new_peak
    param["waveidx"] = np.arange(new_peak - 8, new_peak + 15, dtype=int)
    print(f"    SI waveforms cropped in-memory: {actual_width} → {target} samples "
          f"(samples [{crop_start}:{crop_end}], new peak_loc={new_peak})")
    return waveform, param, int(crop_start), int(crop_end)


def _extract_metric_scores_with_fallback(extracted, session_switch, within_session, param):
    """niter=2 by default; fall back to niter=1 on the known IndexError."""
    try:
        result = ov.extract_metric_scores(extracted, session_switch, within_session, param, niter=2)
        return result, "niter=2", 2
    except IndexError as e:
        if "too many indices for array" in str(e):
            result = ov.extract_metric_scores(extracted, session_switch, within_session, param, niter=1)
            return result, f"niter=1 (fallback from niter=2 IndexError: {e})", 1
        raise


def _compute_match_probability(scores_to_include, candidate_pairs, predictors, param):
    """Naive Bayes posterior P(match) per pair, reshaped to (n_units, n_units)."""
    n_expected = float(coerce_number(param["n_expected_matches"]))
    n_units = float(coerce_number(param["n_units"]))
    prior_match = 1 - (n_expected / (n_units ** 2))
    priors = np.array((prior_match, 1 - prior_match))

    labels = candidate_pairs.astype(int)
    cond = np.unique(labels)

    parameter_kernels = bf.get_parameter_kernels(scores_to_include, labels, cond, param, add_one=1)
    probability = bf.apply_naive_bayes(parameter_kernels, priors, predictors, param, cond)
    output_prob_matrix = probability[:, 1].reshape(int(n_units), int(n_units))
    return output_prob_matrix, parameter_kernels


def _threshold_and_cross_session(output_prob_matrix: np.ndarray, within_session, threshold: float):
    output_threshold = np.zeros_like(output_prob_matrix)
    output_threshold[output_prob_matrix > threshold] = 1

    matches = np.argwhere(output_threshold == 1)
    if matches.ndim == 2 and matches.shape[0] > 0 and matches.shape[1] == 2:
        ws = np.asarray(within_session)
        if ws.dtype != np.bool_:
            ws = ws.astype(bool)
        cross_session_matches = matches[np.logical_not(ws[matches[:, 0], matches[:, 1]])]
    else:
        cross_session_matches = np.empty((0, 2), dtype=int)
    return output_threshold, matches, cross_session_matches


def _make_run_record(run_id, pair_id, method, output_dir):
    return {
        "run_id": run_id,
        "pair_id": pair_id,
        "method": method,
        "status": "started",
        "started_at": datetime.now().isoformat(),
        "finished_at": None,
        "n_units_a": None,
        "n_units_b": None,
        "n_units_total": None,
        "n_matches": None,
        "error_message": None,
        "output_dir": str(output_dir),
    }


def _make_output_dirs(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for sub in ["logs", "results", "qc", "matches", "gui"]:
        (output_dir / sub).mkdir(exist_ok=True)


def _write_error_log(output_dir: Path, exc: Exception) -> None:
    error_log_path = output_dir / "logs" / "error.log"
    error_log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(error_log_path, "w") as f:
        f.write(f"Error: {exc}\n\n")
        f.write(traceback.format_exc())


def _save_common_artefacts(
    output_dir: Path,
    *,
    output_prob_matrix, output_threshold, total_score,
    predictors, scores_to_include, candidate_pairs, parameter_kernels,
    session_switch, session_id, within_session, original_ids, UIDs,
    extracted, channel_pos,
    matches, cross_session_matches,
) -> None:
    """Save the .npy artefacts that both runners write identically."""
    results_dir = output_dir / "results"
    matches_dir = output_dir / "matches"

    np.save(results_dir / "output_prob_matrix.npy", output_prob_matrix)
    np.save(results_dir / "output_threshold.npy", output_threshold)
    np.save(results_dir / "total_score.npy", total_score)
    np.save(results_dir / "predictors.npy", predictors)
    np.save(results_dir / "scores_to_include.npy", scores_to_include)
    np.save(results_dir / "candidate_pairs.npy", candidate_pairs)
    np.save(results_dir / "parameter_kernels.npy", parameter_kernels)

    np.save(results_dir / "session_switch.npy", np.array([session_switch]))
    np.save(results_dir / "session_id.npy", session_id)
    np.save(results_dir / "within_session.npy", within_session)
    np.save(results_dir / "original_ids.npy", original_ids)
    np.save(results_dir / "UIDs.npy", UIDs)

    for k in ["amplitude", "spatial_decay", "avg_centroid", "avg_waveform",
              "avg_waveform_per_tp", "good_wave_idxs", "max_site", "max_site_mean"]:
        out_name = "wave_idx" if k == "good_wave_idxs" else k
        np.save(results_dir / f"{out_name}.npy", extracted[k])
    np.save(results_dir / "channel_positions.npy", channel_pos[0])

    np.save(matches_dir / "matches_all.npy", matches)
    np.save(matches_dir / "matches_cross_session.npy", cross_session_matches)


def _call_save_to_output(output_dir, scores_to_include, cross_session_matches,
                          output_prob_matrix, extracted, total_score,
                          output_threshold, clus_info, param, UIDs):
    """Wrap UnitMatchPy's save_to_output to write MatchTable.csv,
    UM Scores.npz, ClusInfo.pickle, etc. Failures are warned, not raised."""
    try:
        su.save_to_output(
            str(output_dir),
            scores_to_include,
            cross_session_matches,
            output_prob_matrix,
            extracted["avg_centroid"],
            extracted["avg_waveform"],
            extracted["avg_waveform_per_tp"],
            extracted["max_site"],
            total_score,
            output_threshold,
            clus_info,
            param,
            UIDs=UIDs,
            matches_curated=None,
            save_match_table=True,
        )
    except Exception as e:
        print(f"  Warning: save_to_output failed (MatchTable/UM Scores not written): {e}")


# ---------------------------------------------------------------------------
# Per-pair runner
# ---------------------------------------------------------------------------
def run_unitmatch_for_pair(
    session_a: dict,
    session_b: dict,
    method: str,
    output_dir: Path,
    *,
    pair_id: str = "pair",
    match_threshold: float = 0.75,
    good_units_only: bool = True,
    si_backup_dir: Path | None = None,
    extra_metadata: dict | None = None,
) -> dict:
    """Run the full UnitMatch pipeline on a single session pair.

    ``session_a`` and ``session_b`` are dicts describing each session; see
    ``README.md`` for the expected keys (``ks_dir``, ``um_direct_dir``, etc.).
    All artefacts are saved into ``output_dir`` and a run record dict is
    returned (suitable for logging or appending to a runs CSV).

    ``extra_metadata`` is an optional dict that gets merged into
    ``run_info.json`` (use it to record mouse, dates, group labels, etc.).
    """
    output_dir = Path(output_dir)

    sess_change = session_a
    sess_disappear = session_b

    change_paths = collect_session_file_paths(sess_change)
    disappear_paths = collect_session_file_paths(sess_disappear)

    run_id = generate_run_id(pair_id, method)
    _make_output_dirs(output_dir)

    run_record = _make_run_record(run_id, pair_id, method, output_dir)
    tmp_dir = output_dir / "tmp"
    tmp_dir.mkdir(exist_ok=True)

    # provenance fields populated during the run
    metric_mode = None
    niter_used = None
    detected_spike_width = None
    direct_spike_width = None
    si_width_crop_applied = False
    si_crop_start = None
    si_crop_end = None
    ks_meta = None

    try:
        # --- Step 0: Build symlink KS dirs -------------------------------------
        ks_dirs, ks_meta = prepare_ks_dirs_for_um(
            sess_change, sess_disappear, method, tmp_dir, si_backup_dir=si_backup_dir
        )

        # --- Step 1: Detect spike width and seed params ------------------------
        detected_spike_width = _detect_spike_width(Path(ks_dirs[0]) / "RawWaveforms")
        if method == "si":
            direct_spike_width = _detect_spike_width(
                Path(sess_change.get("um_direct_dir", "")) / "RawWaveforms"
            )
            if direct_spike_width is not None:
                print(f"    Direct spike_width (crop target): {direct_spike_width}")

        param = default_params.get_default_param()
        param["KS_dirs"] = ks_dirs
        if detected_spike_width is not None:
            _set_spike_width_params(param, detected_spike_width)
            print(
                f"    Detected spike width: {detected_spike_width}, peak_loc: {param['peak_loc']}, "
                f"waveidx: [{param['waveidx'][0]}-{param['waveidx'][-1]}]"
            )

        wave_paths, unit_label_paths, channel_pos = util.paths_from_KS(ks_dirs)
        param = util.get_probe_geometry(channel_pos[0], param)

        # --- Step 2: Load waveforms and good units -----------------------------
        waveform, session_id, session_switch, within_session, good_units, param = util.load_good_waveforms(
            wave_paths, unit_label_paths, param, good_units_only=good_units_only
        )

        # --- Step 2b: SI crop to match direct width ----------------------------
        if method == "si" and direct_spike_width is not None:
            waveform, param, si_crop_start, si_crop_end = _crop_si_to_direct_width(
                waveform, param, direct_spike_width
            )
            si_width_crop_applied = si_crop_start is not None

        n_units_a = len(good_units[0]) if len(good_units) > 0 else 0
        n_units_b = len(good_units[1]) if len(good_units) > 1 else 0
        run_record["n_units_a"] = n_units_a
        run_record["n_units_b"] = n_units_b
        run_record["n_units_total"] = int(coerce_number(param.get("n_units", n_units_a + n_units_b)))

        clus_info = {
            "good_units": good_units,
            "session_switch": session_switch,
            "session_id": session_id,
            "original_ids": np.concatenate(good_units),
        }

        # --- Step 3: Extract per-unit waveform properties ----------------------
        extracted = ov.extract_parameters(waveform, channel_pos, clus_info, param)

        # --- Step 4: Pairwise metric scores (with niter=1 fallback) ------------
        (total_score, candidate_pairs, scores_to_include, predictors), metric_mode, niter_used = (
            _extract_metric_scores_with_fallback(extracted, session_switch, within_session, param)
        )

        # --- Step 5: Naive Bayes match probability ----------------------------
        output_prob_matrix, parameter_kernels = _compute_match_probability(
            scores_to_include, candidate_pairs, predictors, param
        )

        # --- Step 6: Threshold + identify cross-session matches ---------------
        output_threshold, matches, cross_session_matches = _threshold_and_cross_session(
            output_prob_matrix, within_session, match_threshold
        )
        run_record["n_matches"] = int(len(cross_session_matches))

        # --- Step 7: Assign UIDs -----------------------------------------------
        try:
            UIDs = aid.assign_unique_id(output_prob_matrix, param, clus_info)
        except Exception:
            UIDs = clus_info["original_ids"].copy()

        # --- Step 8: Within-unit stability proxy -------------------------------
        avg_waveform = extracted["avg_waveform"]
        max_site = extracted["max_site"]
        split_half_stability = _compute_split_half_stability(avg_waveform, max_site)
        if split_half_stability is None:
            split_half_stability = np.full((int(param["n_units"]),), np.nan, dtype=float)

        # --- Step 9: Save outputs ----------------------------------------------
        _save_common_artefacts(
            output_dir,
            output_prob_matrix=output_prob_matrix, output_threshold=output_threshold,
            total_score=total_score, predictors=predictors,
            scores_to_include=scores_to_include, candidate_pairs=candidate_pairs,
            parameter_kernels=parameter_kernels,
            session_switch=session_switch, session_id=session_id,
            within_session=within_session, original_ids=clus_info["original_ids"], UIDs=UIDs,
            extracted=extracted, channel_pos=channel_pos,
            matches=matches, cross_session_matches=cross_session_matches,
        )
        # Pair-specific extras
        np.save(output_dir / "results" / "good_units_a.npy", good_units[0])
        np.save(output_dir / "results" / "good_units_b.npy", good_units[1])
        np.save(output_dir / "results" / "split_half_stability.npy", split_half_stability)

        _call_save_to_output(output_dir, scores_to_include, cross_session_matches,
                              output_prob_matrix, extracted, total_score,
                              output_threshold, clus_info, param, UIDs)

        # --- run_info.json -----------------------------------------------------
        param_clean = {
            k: (v.tolist() if isinstance(v, np.ndarray) else coerce_number(v))
            for k, v in param.items()
            if not callable(v) and k != "KS_dirs"
        }
        run_info = {
            "run_id": run_id,
            "pair_id": pair_id,
            "method": method,
            "match_threshold": float(match_threshold),
            "good_units_only": bool(good_units_only),
            "n_units_a": int(n_units_a),
            "n_units_b": int(n_units_b),
            "n_units_total": int(run_record["n_units_total"]),
            "n_matches": int(run_record["n_matches"]),
            "started_at": run_record["started_at"],
            "finished_at": datetime.now().isoformat(),
            "metric_mode": metric_mode,
            "niter_used": int(niter_used) if niter_used is not None else None,
            "detected_spike_width": detected_spike_width,
            "direct_spike_width": direct_spike_width,
            "si_width_crop_applied": si_width_crop_applied,
            "si_crop_start": si_crop_start,
            "si_crop_end": si_crop_end,
            "ks_dirs": ks_dirs,
            "ks_meta": ks_meta,
            "session_files_a": change_paths,
            "session_files_b": disappear_paths,
            "param_summary": clean_param_summary(param),
            "param": param_clean,
        }
        if extra_metadata:
            run_info["extra_metadata"] = extra_metadata
        with open(output_dir / "run_info.json", "w") as f:
            json.dump(run_info, f, indent=2, default=str)

        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)

        run_record["status"] = "success"
        run_record["finished_at"] = datetime.now().isoformat()
        print(f"  ✓ {method}: {n_units_a} + {n_units_b} units → {run_record['n_matches']} matches")

    except Exception as e:
        run_record["status"] = "failed"
        run_record["finished_at"] = datetime.now().isoformat()
        run_record["error_message"] = str(e)
        _write_error_log(output_dir, e)

        # Best-effort minimal run_info for audit
        try:
            failed_info = {
                "run_id": run_id, "pair_id": pair_id, "method": method,
                "status": "failed", "error_message": str(e),
                "started_at": run_record["started_at"],
                "finished_at": run_record["finished_at"],
                "metric_mode": metric_mode, "niter_used": niter_used,
                "detected_spike_width": detected_spike_width,
                "ks_dirs": [], "ks_meta": ks_meta or [],
                "session_files_a": change_paths,
                "session_files_b": disappear_paths,
            }
            if extra_metadata:
                failed_info["extra_metadata"] = extra_metadata
            with open(output_dir / "run_info.json", "w") as f:
                json.dump(failed_info, f, indent=2, default=str)
        except Exception:
            pass

        print(f"  ✗ {method}: {e}")

    return run_record


# ---------------------------------------------------------------------------
# Multi-session group runner
# ---------------------------------------------------------------------------
def run_unitmatch_for_group(
    sessions: list[dict],
    method: str,
    output_dir: Path,
    *,
    group_id: str = "group",
    match_threshold: float = 0.75,
    good_units_only: bool = True,
    si_backup_dir: Path | None = None,
    extra_metadata: dict | None = None,
) -> dict:
    """Run UnitMatch across N sessions (multi-session group).

    ``sessions`` is a list of session dicts, each with the same keys as the
    pair runner's ``session_a`` / ``session_b``. All artefacts are saved into
    ``output_dir``; a run record dict is returned.
    """
    output_dir = Path(output_dir)
    n_sessions = len(sessions)

    run_id = generate_run_id(group_id, method)
    _make_output_dirs(output_dir)

    run_record = _make_run_record(run_id, group_id, method, output_dir)
    tmp_dir = output_dir / "tmp"
    tmp_dir.mkdir(exist_ok=True)

    metric_mode = None
    niter_used = None
    detected_spike_width = None
    direct_spike_width = None
    si_width_crop_applied = False
    si_crop_start = None
    si_crop_end = None
    ks_meta = None

    try:
        ks_dirs, ks_meta = prepare_ks_dirs_for_group(
            sessions, method, tmp_dir, si_backup_dir=si_backup_dir
        )

        detected_spike_width = _detect_spike_width(Path(ks_dirs[0]) / "RawWaveforms")
        if method == "si" and sessions:
            direct_spike_width = _detect_spike_width(
                Path(sessions[0].get("um_direct_dir", "")) / "RawWaveforms"
            )
            if direct_spike_width is not None:
                print(f"    Direct spike_width (crop target): {direct_spike_width}")

        param = default_params.get_default_param()
        param["KS_dirs"] = ks_dirs
        if detected_spike_width is not None:
            _set_spike_width_params(param, detected_spike_width)
            print(f"    Detected spike width: {detected_spike_width}")

        wave_paths, unit_label_paths, channel_pos = util.paths_from_KS(ks_dirs)
        param = util.get_probe_geometry(channel_pos[0], param)

        waveform, session_id, session_switch, within_session, good_units, param = util.load_good_waveforms(
            wave_paths, unit_label_paths, param, good_units_only=good_units_only
        )

        if method == "si" and direct_spike_width is not None:
            waveform, param, si_crop_start, si_crop_end = _crop_si_to_direct_width(
                waveform, param, direct_spike_width
            )
            si_width_crop_applied = si_crop_start is not None

        n_units_per_session = [len(gu) for gu in good_units]
        run_record["n_units_a"] = n_units_per_session[0] if n_units_per_session else 0
        run_record["n_units_b"] = sum(n_units_per_session[1:]) if len(n_units_per_session) > 1 else 0
        run_record["n_units_total"] = int(coerce_number(param.get("n_units", sum(n_units_per_session))))

        clus_info = {
            "good_units": good_units,
            "session_switch": session_switch,
            "session_id": session_id,
            "original_ids": np.concatenate(good_units),
        }

        extracted = ov.extract_parameters(waveform, channel_pos, clus_info, param)
        (total_score, candidate_pairs, scores_to_include, predictors), metric_mode, niter_used = (
            _extract_metric_scores_with_fallback(extracted, session_switch, within_session, param)
        )

        output_prob_matrix, parameter_kernels = _compute_match_probability(
            scores_to_include, candidate_pairs, predictors, param
        )
        output_threshold, matches, cross_session_matches = _threshold_and_cross_session(
            output_prob_matrix, within_session, match_threshold
        )
        run_record["n_matches"] = int(len(cross_session_matches))

        try:
            UIDs = aid.assign_unique_id(output_prob_matrix, param, clus_info)
        except Exception:
            UIDs = clus_info["original_ids"].copy()

        # --- Save outputs ------------------------------------------------------
        _save_common_artefacts(
            output_dir,
            output_prob_matrix=output_prob_matrix, output_threshold=output_threshold,
            total_score=total_score, predictors=predictors,
            scores_to_include=scores_to_include, candidate_pairs=candidate_pairs,
            parameter_kernels=parameter_kernels,
            session_switch=session_switch, session_id=session_id,
            within_session=within_session, original_ids=clus_info["original_ids"], UIDs=UIDs,
            extracted=extracted, channel_pos=channel_pos,
            matches=matches, cross_session_matches=cross_session_matches,
        )
        # Group-specific extras: per-session good_units arrays
        for i, gu in enumerate(good_units):
            np.save(output_dir / "results" / f"good_units_session_{i}.npy", gu)

        _call_save_to_output(output_dir, scores_to_include, cross_session_matches,
                              output_prob_matrix, extracted, total_score,
                              output_threshold, clus_info, param, UIDs)

        run_info = {
            "run_id": run_id,
            "group_id": group_id,
            "method": method,
            "n_sessions": n_sessions,
            "match_threshold": float(match_threshold),
            "good_units_only": bool(good_units_only),
            "n_units_per_session": n_units_per_session,
            "n_units_total": int(run_record["n_units_total"]),
            "n_matches": int(run_record["n_matches"]),
            "started_at": run_record["started_at"],
            "finished_at": datetime.now().isoformat(),
            "metric_mode": metric_mode,
            "niter_used": int(niter_used) if niter_used is not None else None,
            "detected_spike_width": detected_spike_width,
            "direct_spike_width": direct_spike_width,
            "si_width_crop_applied": si_width_crop_applied,
            "si_crop_start": si_crop_start,
            "si_crop_end": si_crop_end,
            "ks_dirs": ks_dirs,
            "ks_meta": ks_meta,
        }
        if extra_metadata:
            run_info["extra_metadata"] = extra_metadata
        with open(output_dir / "run_info.json", "w") as f:
            json.dump(run_info, f, indent=2, default=str)

        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)

        run_record["status"] = "success"
        run_record["finished_at"] = datetime.now().isoformat()
        print(f"  ✓ {method}: {n_sessions} sessions, {run_record['n_units_total']} units → "
              f"{run_record['n_matches']} cross-session matches")

    except Exception as e:
        run_record["status"] = "failed"
        run_record["finished_at"] = datetime.now().isoformat()
        run_record["error_message"] = str(e)
        _write_error_log(output_dir, e)
        print(f"  ✗ {method}: {e}")

    return run_record


# ---------------------------------------------------------------------------
# Cross-session edge extraction (one-to-one, UID-based)
# ---------------------------------------------------------------------------
def extract_cross_session_edges(
    run_dir: Path,
    *,
    save: bool = True,
    session_id_a: str = "A",
    session_id_b: str = "B",
) -> pd.DataFrame | None:
    """Read a saved run's MatchTable + ClusInfo + MatchProb and emit a tidy
    edges DataFrame: one row per cross-session unit pair, UID-based one-to-one.

    Each row carries ``cluster_id_A``, ``cluster_id_B``, the matching ``uid``,
    the symmetric ``P_match``, the directional probabilities, and one column
    per UnitMatch predictor score.

    If ``save`` is True, also writes ``run_dir/matches/cross_session_edges.csv``.
    Returns the DataFrame (or ``None`` if the required artefacts are missing).
    """
    run_dir = Path(run_dir)
    match_table_path = run_dir / "MatchTable.csv"
    clus_info_path = run_dir / "ClusInfo.pickle"
    prob_matrix_path = run_dir / "MatchProb.npy"
    scores_path = run_dir / "UM Scores.npz"

    if not all(p.exists() for p in [match_table_path, clus_info_path, prob_matrix_path]):
        return None

    match_table = pd.read_csv(match_table_path)
    prob_matrix = np.load(prob_matrix_path)
    with open(clus_info_path, "rb") as f:
        clus_info = pickle.load(f)

    session_id = clus_info["session_id"]
    original_ids = clus_info["original_ids"].squeeze()
    n_units = len(original_ids)

    scores = dict(np.load(scores_path)) if scores_path.exists() else {}

    diagonal_idx = [i * n_units + i for i in range(n_units)]
    diagonal_rows = match_table.iloc[diagonal_idx].reset_index(drop=True)

    uid_to_units: dict[int, list[dict]] = {}
    for unit_idx in range(n_units):
        uid = int(diagonal_rows.iloc[unit_idx]["UID int 1"])
        uid_to_units.setdefault(uid, []).append({
            "idx": unit_idx,
            "session": int(session_id[unit_idx]),
            "orig_id": int(original_ids[unit_idx]),
        })

    edges = []
    for uid, units in uid_to_units.items():
        if len({u["session"] for u in units}) <= 1:
            continue
        for i, u1 in enumerate(units):
            for u2 in units[i + 1:]:
                if u1["session"] == u2["session"]:
                    continue
                uA, uB = (u1, u2) if u1["session"] == 0 else (u2, u1)
                idx_A, idx_B = uA["idx"], uB["idx"]
                edge = {
                    "session_id_A": session_id_a,
                    "session_id_B": session_id_b,
                    "cluster_id_A": uA["orig_id"],
                    "cluster_id_B": uB["orig_id"],
                    "idx_A": int(idx_A),
                    "idx_B": int(idx_B),
                    "uid": uid,
                    "P_match": float((prob_matrix[idx_A, idx_B] + prob_matrix[idx_B, idx_A]) / 2),
                    "P_match_A_to_B": float(prob_matrix[idx_A, idx_B]),
                    "P_match_B_to_A": float(prob_matrix[idx_B, idx_A]),
                }
                for score_name, score_matrix in scores.items():
                    if score_matrix.shape == (n_units, n_units):
                        edge[f"score_{score_name}"] = float(
                            (score_matrix[idx_A, idx_B] + score_matrix[idx_B, idx_A]) / 2
                        )
                edges.append(edge)

    edges_df = pd.DataFrame(edges) if edges else pd.DataFrame()
    if save and len(edges_df) > 0:
        matches_dir = run_dir / "matches"
        matches_dir.mkdir(parents=True, exist_ok=True)
        edges_df.to_csv(matches_dir / "cross_session_edges.csv", index=False)
    return edges_df
