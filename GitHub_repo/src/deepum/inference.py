"""DeepUnitMatch inference: neural-net similarity → initial matches → Naive
Bayes refinement → UID tracking → save.

Two entry points:
- ``run_deepum_for_pair``: match units across one pair of sessions
- ``run_deepum_for_group``: match units across N sessions (multi-session group)
"""

from __future__ import annotations

import json
import shutil
import tempfile
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import UnitMatchPy.assign_unique_id as aid
import UnitMatchPy.bayes_functions as bf
import UnitMatchPy.default_params as default_params
import UnitMatchPy.metric_functions as mf
import UnitMatchPy.overlord as ov
import UnitMatchPy.save_utils as su
import UnitMatchPy.utils as util
from DeepUnitMatch.utils import helpers
from DeepUnitMatch.testing import test

from ..io_helpers import (
    clean_param_summary,
    coerce_number,
    generate_run_id,
    link_session_dir,
)


# ---------------------------------------------------------------------------
# Setup helpers
# ---------------------------------------------------------------------------
def _build_ks_dir(session: dict, tmp_parent: Path, name: str) -> str:
    sess_tmp = Path(tmp_parent) / name
    link_session_dir(session, name, "direct", sess_tmp, si_backup_dir=None)
    return str(sess_tmp)


def _sorted_snippet_unit_ids(snippet_dir: Path) -> np.ndarray:
    files = sorted(p.name for p in Path(snippet_dir).iterdir())
    return np.array(sorted({helpers.get_unit_id(f) for f in files if f.endswith("_RawSpikes.npy")}))


def _load_latest_model(model_dir: Path, experiment_name: str, device: str):
    ckpt_dir = Path(model_dir) / "experiments" / experiment_name / "ckpt"
    ckpts = sorted(ckpt_dir.glob("ckpt_epoch_*"), key=lambda p: int(p.name.split("_")[-1]))
    if not ckpts:
        raise FileNotFoundError(f"No fine-tuned checkpoint found in {ckpt_dir}")
    return test.load_trained_model(device=str(device), read_path=str(ckpts[-1])), ckpts[-1]


def _link_snippets(snippets_dir: Path, session_idx_map: dict, session_ids: list[str],
                   snippet_data_dir: Path) -> None:
    """Symlink each session's preprocessed-snippets dir into ``snippet_data_dir``
    as ``0/``, ``1/``, ..."""
    snippet_data_dir.mkdir()
    for i, sid in enumerate(session_ids):
        src = Path(snippets_dir) / "processed_waveforms" / str(session_idx_map[sid])
        (snippet_data_dir / str(i)).symlink_to(src)


def _filter_waveforms_to_snippets(
    waveform: np.ndarray,
    session_id: np.ndarray,
    good_units: list[np.ndarray],
    snippet_data_dir: Path,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], list[int]]:
    """UnitMatchPy may load more units than DeepUM has snippets for (e.g. units
    that lacked enough spikes to produce a snippet). Reorder & filter the
    waveform tensor so it matches the snippet ordering exactly."""
    n_sessions = len(good_units)
    snippet_ids_per_sess = [_sorted_snippet_unit_ids(snippet_data_dir / str(i)) for i in range(n_sessions)]

    keep_masks, sort_orders = [], []
    for i in range(n_sessions):
        wf_ids = np.asarray(good_units[i]).squeeze()
        keep = np.isin(wf_ids, snippet_ids_per_sess[i])
        keep_masks.append(keep)
        sort_orders.append(np.argsort(wf_ids[keep]))

    reorder_idx, offset, new_good_units = [], 0, []
    for i in range(n_sessions):
        wf_ids = np.asarray(good_units[i]).squeeze()
        keep, order = keep_masks[i], sort_orders[i]
        reorder_idx.extend((np.where(keep)[0][order] + offset).tolist())
        new_good_units.append(wf_ids[keep][order].reshape(-1, 1))
        offset += len(wf_ids)

    reorder_idx = np.array(reorder_idx)
    waveform = waveform[reorder_idx]
    session_id = session_id[reorder_idx]
    n_units_per_session = [len(snippet_ids_per_sess[i]) for i in range(n_sessions)]

    # Ordering invariant: filtered waveform IDs must equal the snippet IDs
    for i in range(n_sessions):
        assert np.array_equal(np.asarray(new_good_units[i]).squeeze(), snippet_ids_per_sess[i]), (
            f"Unit ordering mismatch in session {i}"
        )
    return waveform, session_id, new_good_units, n_units_per_session


# ---------------------------------------------------------------------------
# Naive Bayes refinement (called per session pair)
# ---------------------------------------------------------------------------
def _refine_one_block(
    sim_block: np.ndarray,
    good_units_a: np.ndarray,
    good_units_b: np.ndarray,
    session_id_block: np.ndarray,
    extracted: dict,
    block_mask: np.ndarray,
    snippet_data_dir: str,
    param: dict,
    dist_thresh: float,
    rs1: int,
    rs2: int,
) -> tuple[np.ndarray, np.ndarray, dict, np.ndarray, np.ndarray]:
    """Run the per-block NB pipeline (initial matches → drift correct →
    centroid distance → kernel + Bayes). Returns
    ``(prob_matrix, centroid_dist, kernels, predictors, labels)``."""
    n_a, n_b = len(good_units_a), len(good_units_b)
    n = n_a + n_b
    session_switch_pair = np.array([0, n_a, n])

    df = helpers.create_dataframe([good_units_a, good_units_b], sim_block, session_list=[rs1, rs2])
    df = test.get_matches(df, sim_block, session_id_block, snippet_data_dir, dist_thresh=dist_thresh)

    labels = np.eye(n)
    subsid = np.array([rs1] * n_a + [rs2] * n_b)
    for (r1, r2), block_df in df.groupby(by=["RecSes1", "RecSes2"]):
        if r1 == r2:
            continue
        units_r1 = np.asarray(good_units_a if r1 == rs1 else good_units_b).squeeze()
        units_r2 = np.asarray(good_units_b if r2 == rs2 else good_units_a).squeeze()
        as_matrix = block_df["match"].values.reshape(len(units_r1), len(units_r2)).astype(int)
        labels[np.ix_(subsid == r1, subsid == r2)] = as_matrix

    avg_centroid = extracted["avg_centroid"][:, block_mask, :]
    avg_waveform_per_tp = extracted["avg_waveform_per_tp"][:, block_mask, :, :]
    avg_waveform_per_tp = mf.drift_correct_session_pair(
        labels.astype(bool), session_switch_pair, avg_centroid, avg_waveform_per_tp, 0, param
    )
    avg_waveform_per_tp_flip = mf.flip_dim(avg_waveform_per_tp, param, n)
    euclid_dist = mf.get_Euclidean_dist(avg_waveform_per_tp_flip, param, n)
    centroid_dist, _ = mf.centroid_metrics(euclid_dist, param)

    scores = {"similarity": sim_block, "distance": centroid_dist}
    n_units_sq = int(np.sqrt(len(df)))
    priors = np.array([1 - 2 / n_units_sq, 2 / n_units_sq])
    kernels = bf.get_parameter_kernels(scores, labels, np.unique(labels), param)
    predictors = np.stack(list(scores.values()), axis=2)
    probability = bf.apply_naive_bayes(kernels, priors, predictors, param, np.unique(labels))
    prob_matrix = probability[:, 1].reshape(n_units_sq, n_units_sq)
    return prob_matrix, centroid_dist, kernels, predictors, labels


# ---------------------------------------------------------------------------
# Save outputs
# ---------------------------------------------------------------------------
def _save_run(
    output_dir: Path,
    *,
    probs, sim_matrix, final_matches, centroid_dist,
    extracted, channel_pos, good_units,
    session_id, session_switch, within_session,
    clus_info, param, UIDs,
    kernels, predictors, labels,
    match_threshold,
    run_id, pair_id, started_at,
    session_ids, n_matches,
    extra_metadata: dict | None = None,
) -> None:
    """Save all run artefacts in the same layout as 01_run_unitmatch outputs."""
    for sub in ("results", "matches", "logs", "qc", "gui"):
        (output_dir / sub).mkdir(parents=True, exist_ok=True)

    results_dir = output_dir / "results"
    matches_dir = output_dir / "matches"

    output_threshold = (probs > match_threshold).astype(int)
    np.save(results_dir / "output_prob_matrix.npy", probs)
    np.save(results_dir / "output_threshold.npy", output_threshold)
    np.save(results_dir / "sim_matrix.npy", sim_matrix)
    if predictors is not None:
        np.save(results_dir / "predictors.npy", predictors)
    if kernels is not None:
        np.save(results_dir / "parameter_kernels.npy", kernels)
    if labels is not None:
        np.save(results_dir / "candidate_pairs.npy", labels)

    np.save(results_dir / "session_switch.npy", np.array([session_switch]))
    np.save(results_dir / "session_id.npy", session_id)
    np.save(results_dir / "within_session.npy", within_session)
    for i, gu in enumerate(good_units):
        np.save(results_dir / f"good_units_session_{i}.npy", gu)
    np.save(results_dir / "original_ids.npy", clus_info["original_ids"])
    np.save(results_dir / "UIDs.npy", UIDs)

    for k in ("amplitude", "spatial_decay", "avg_centroid", "avg_waveform",
              "avg_waveform_per_tp", "good_wave_idxs", "max_site", "max_site_mean"):
        if k in extracted:
            np.save(results_dir / f"{'wave_idx' if k == 'good_wave_idxs' else k}.npy", extracted[k])
    np.save(results_dir / "channel_positions.npy", channel_pos[0])

    all_matches = np.argwhere(final_matches)
    ws = np.asarray(within_session).astype(bool)
    if all_matches.size and all_matches.shape[1] == 2:
        cross = all_matches[~ws[all_matches[:, 0], all_matches[:, 1]]]
    else:
        cross = np.empty((0, 2), dtype=int)
    np.save(matches_dir / "matches_all.npy", all_matches)
    np.save(matches_dir / "matches_cross_session.npy", cross)

    try:
        su.save_to_output(
            str(output_dir),
            {"distance": centroid_dist},
            np.argwhere(final_matches),
            probs,
            extracted.get("avg_centroid"),
            extracted.get("avg_waveform"),
            extracted.get("avg_waveform_per_tp"),
            extracted.get("max_site"),
            centroid_dist, final_matches, clus_info, param,
            UIDs=UIDs, matches_curated=None, save_match_table=True,
        )
    except Exception as e:
        print(f"  Warning: save_to_output failed: {e}")

    param_clean = {
        k: (v.tolist() if isinstance(v, np.ndarray) else coerce_number(v))
        for k, v in param.items() if not callable(v) and k != "KS_dirs"
    }
    run_info = {
        "run_id": run_id,
        "pair_id": pair_id,
        "method": "deepum",
        "match_threshold": float(match_threshold),
        "n_units_total": int(param.get("n_units", len(session_id))),
        "n_units_a": int(len(good_units[0])) if len(good_units) > 0 else 0,
        "n_units_b": int(sum(len(g) for g in good_units[1:])) if len(good_units) > 1 else 0,
        "n_matches": int(n_matches),
        "n_sessions": len(good_units),
        "session_ids": session_ids,
        "n_units_per_session": [int(len(gu)) for gu in good_units],
        "started_at": started_at,
        "finished_at": datetime.now().isoformat(),
        "param_summary": clean_param_summary(param),
        "param": param_clean,
    }
    if extra_metadata:
        run_info["extra_metadata"] = extra_metadata
    with open(output_dir / "run_info.json", "w") as f:
        json.dump(run_info, f, indent=2, default=str)


# ---------------------------------------------------------------------------
# Public runners
# ---------------------------------------------------------------------------
def _run_inference(
    sessions: list[dict],
    snippets_dir: Path,
    session_idx_map: dict,
    model_dir: Path,
    output_dir: Path,
    *,
    pair_id: str,
    match_threshold: float,
    dist_thresh: float,
    device: str,
    experiment_name: str,
    extra_metadata: dict | None,
) -> dict:
    """Shared inference body. Works for both pair (N=2) and group (N>=2)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    session_ids = [s["session_id"] for s in sessions]
    n_sessions = len(sessions)

    run_id = generate_run_id(pair_id, "deepum")
    started_at = datetime.now().isoformat()
    run_record = {
        "run_id": run_id, "pair_id": pair_id, "method": "deepum",
        "status": "started", "started_at": started_at, "finished_at": None,
        "n_units_total": None, "n_matches": None,
        "error_message": None, "output_dir": str(output_dir),
    }

    model, ckpt_path = _load_latest_model(model_dir, experiment_name, device)
    print(f"Loaded model from {ckpt_path.name}")

    with tempfile.TemporaryDirectory(prefix="deepUM_inf_") as tmp:
        try:
            ks_dirs = [_build_ks_dir(s, Path(tmp), f"sess_{i}") for i, s in enumerate(sessions)]

            param = default_params.get_default_param()
            param["KS_dirs"] = ks_dirs
            wave_paths, unit_label_paths, channel_pos = util.paths_from_KS(ks_dirs)
            param = util.get_probe_geometry(channel_pos[0], param)
            (waveform, session_id, _, _, good_units, param) = util.load_good_waveforms(
                wave_paths, unit_label_paths, param, good_units_only=True
            )

            snippet_data_dir = Path(tmp) / "snippet_data"
            _link_snippets(snippets_dir, session_idx_map, session_ids, snippet_data_dir)

            waveform, session_id, good_units, n_units_per_session = _filter_waveforms_to_snippets(
                waveform, session_id, good_units, snippet_data_dir
            )

            n_total = sum(n_units_per_session)
            param["n_units"] = n_total
            param["good_units"] = good_units
            session_switch = np.array([0] + list(np.cumsum(n_units_per_session)))
            within_session = (session_id[:, None] == session_id).astype(int)

            run_record["n_units_total"] = n_total
            print(f"  Sessions: {' + '.join(map(str, n_units_per_session))} = {n_total} total units")

            if n_total == 0 or any(n == 0 for n in n_units_per_session):
                run_record["status"] = "skipped"
                run_record["error_message"] = "insufficient units"
                return run_record

            # Neural net inference
            sim_matrix = test.inference(model, str(snippet_data_dir))

            # Extract waveform properties (used by NB refinement)
            clus_info = {
                "good_units": good_units,
                "session_switch": session_switch,
                "session_id": session_id,
                "original_ids": np.concatenate([np.asarray(g).squeeze() for g in good_units]),
            }
            extracted = ov.extract_parameters(waveform, channel_pos, clus_info, param)

            # NB refinement: compute probs and centroid distance per (r1, r2) pair
            probs = np.zeros_like(sim_matrix)
            distance_matrix = np.zeros_like(sim_matrix)
            kernels = predictors = labels = None

            for r1 in range(n_sessions):
                for r2 in range(n_sessions):
                    if r1 >= r2:
                        continue
                    mask = np.isin(session_id, [r1, r2])
                    sim_block = sim_matrix[mask][:, mask]
                    indices = np.where(mask)[0]
                    block_probs, block_dist, k, pred, lbl = _refine_one_block(
                        sim_block,
                        good_units[r1], good_units[r2],
                        session_id[indices],
                        extracted,
                        mask,
                        str(snippet_data_dir),
                        param,
                        dist_thresh,
                        r1, r2,
                    )
                    probs[np.ix_(mask, mask)] = block_probs
                    distance_matrix[np.ix_(mask, mask)] = block_dist
                    kernels, predictors, labels = k, pred, lbl

            # Final matches via directional filter + UID assignment
            within_session_mask = 1 - within_session
            util.evaluate_output(probs, param, within_session_mask, session_switch,
                                  match_threshold=match_threshold)
            final_matches = test.directional_filter(probs, session_id, match_threshold)
            n_matches = int(final_matches.sum()) // 2
            UIDs = aid.assign_unique_id(probs, param, clus_info)

            _save_run(
                output_dir,
                probs=probs, sim_matrix=sim_matrix,
                final_matches=final_matches, centroid_dist=distance_matrix,
                extracted=extracted, channel_pos=channel_pos, good_units=good_units,
                session_id=session_id, session_switch=session_switch,
                within_session=within_session,
                clus_info=clus_info, param=param, UIDs=UIDs,
                kernels=kernels, predictors=predictors, labels=labels,
                match_threshold=match_threshold,
                run_id=run_id, pair_id=pair_id, started_at=started_at,
                session_ids=session_ids, n_matches=n_matches,
                extra_metadata=extra_metadata,
            )

            run_record["status"] = "success"
            run_record["finished_at"] = datetime.now().isoformat()
            run_record["n_matches"] = n_matches
            print(f"  ✓ {n_matches} matches across {n_sessions} sessions")
            print(f"  Saved to: {output_dir}")

        except Exception as e:
            run_record["status"] = "failed"
            run_record["finished_at"] = datetime.now().isoformat()
            run_record["error_message"] = str(e)
            err = output_dir / "logs" / "error.log"
            err.parent.mkdir(parents=True, exist_ok=True)
            err.write_text(f"Error: {e}\n\n{traceback.format_exc()}")
            print(f"  ✗ {e}")

    return run_record


def run_deepum_for_pair(
    session_a: dict,
    session_b: dict,
    snippets_dir: Path,
    session_idx_map: dict,
    model_dir: Path,
    output_dir: Path,
    *,
    pair_id: str = "pair",
    match_threshold: float = 0.5,
    dist_thresh: float = 50.0,
    device: str = "cpu",
    experiment_name: str = "deepUM",
    extra_metadata: dict | None = None,
) -> dict:
    """Run DeepUnitMatch inference on one session pair. Both sessions must have
    been preprocessed and present in ``session_idx_map``."""
    return _run_inference(
        [session_a, session_b],
        snippets_dir, session_idx_map, model_dir, output_dir,
        pair_id=pair_id, match_threshold=match_threshold,
        dist_thresh=dist_thresh, device=device,
        experiment_name=experiment_name, extra_metadata=extra_metadata,
    )


def run_deepum_for_group(
    sessions: list[dict],
    snippets_dir: Path,
    session_idx_map: dict,
    model_dir: Path,
    output_dir: Path,
    *,
    group_id: str = "group",
    match_threshold: float = 0.5,
    dist_thresh: float = 50.0,
    device: str = "cpu",
    experiment_name: str = "deepUM",
    extra_metadata: dict | None = None,
) -> dict:
    """Run DeepUnitMatch inference on N sessions (multi-session group)."""
    return _run_inference(
        sessions,
        snippets_dir, session_idx_map, model_dir, output_dir,
        pair_id=group_id, match_threshold=match_threshold,
        dist_thresh=dist_thresh, device=device,
        experiment_name=experiment_name, extra_metadata=extra_metadata,
    )
