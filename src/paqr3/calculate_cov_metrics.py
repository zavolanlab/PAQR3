"""Coverage metrics and PAS usage evaluation for PAQR3."""

import concurrent.futures
import json
import logging
import multiprocessing
import time
from functools import partial

import numpy as np
import pandas as pd  # type: ignore
import pyBigWig  # type: ignore

logger = logging.getLogger(__name__)


def json_serial(obj):
    """JSON serialiser for NumPy types; pass as json.dump default.

    Args:
        obj: Object to serialise.

    Returns:
        float, int, or list.

    Raises:
        TypeError: If obj is not a recognised NumPy type.
    """
    if isinstance(obj, (np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.int32, np.int64)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Type {type(obj)} not serializable")


# Per-segment outcome of the PAS usage evaluation (`status` column of the
# segment results).  Only "quantified" segments contribute PAS usages.
STATUS_QUANTIFIED = "quantified"  # usage pattern found; PAS usages reported
STATUS_ZERO_COVERAGE = "zero_coverage"  # no coverage in the whole segment
STATUS_NO_PAS = "no_pas"  # segment contains no PAS
STATUS_TOO_MANY_PAS = "too_many_pas"  # more PAS clusters than max_pas_count
STATUS_BELOW_F_THRESHOLD = "below_f_threshold"  # no pattern reached the F
STATUS_NO_DROP = "no_drop"  # coverage does not drop after the PAS


def _skipped_result(status, unique_pas_ids, debug_info=None):
    """Result dict for a segment that yields no PAS usages.

    Args:
        status: One of the STATUS_* values other than STATUS_QUANTIFIED.
        unique_pas_ids: PAS IDs in the segment, in transcript order.
        debug_info: Optional details for the debug JSON.

    Returns:
        Result dict with the same keys as a quantified result.
    """
    return {
        "status": status,
        "pas_usage": {},
        "f_stat": None,
        "drop_cov": [],
        "sum_drop_cov": None,
        "used_combos": [],
        "debug_info": debug_info,
        "unique_pas_ids": unique_pas_ids,
    }


def _assign_cluster_ids(
    pas_centers: list,
    cluster_distance: float,
) -> list[int]:
    """Assign a cluster ID to each PAS based on centre-to-centre distance.

    Consecutive PAS whose centres are within cluster_distance bp of
    each other receive the same cluster ID.  IDs are 0-based integers
    that increase whenever a gap exceeds the threshold.

    Args:
        pas_centers: Centre coordinates (float or None) for each PAS
            in gene order.  None entries force a cluster break.
        cluster_distance: Maximum centre-to-centre distance to merge.

    Returns:
        List of integer cluster IDs, same length as pas_centers.
    """
    if not pas_centers:
        return []
    ids = [0]
    current = 0
    for k in range(1, len(pas_centers)):
        p1, p2 = pas_centers[k - 1], pas_centers[k]
        if p1 is None or p2 is None or abs(p2 - p1) > cluster_distance:
            current += 1
        ids.append(current)
    return ids


def evaluate_all_pas_usage_patterns(
    subsegments,
    segment_id,
    debug=False,
    max_pas_count=10,
    f_stat_threshold=100,
    cluster_distance=0,
):
    """Find PAS usage patterns satisfying monotonicity and F-stat criteria.

    Uses a pruned DFS over binary assignment patterns on PAS clusters,
    keeping those where coverage is non-increasing across groups and
    whose F-statistic meets the threshold.  Nearby PAS within
    cluster_distance are merged into a single unit for the ANOVA; their
    individual drops are then distributed proportionally by atlas_rpm.

    Args:
        subsegments: List of sub-segment dicts with coverage (numpy
            array), pas_id ("." for non-PAS), and optionally
            pas_start, pas_end, atlas_rpm keys.
        segment_id: Used in debug log messages.
        debug: Emit verbose per-pattern log messages.
        max_pas_count: Skip segments with more clusters than this.
        f_stat_threshold: Minimum F-statistic to retain a pattern.
        cluster_distance: Maximum centre-to-centre distance (bp) to
            merge consecutive PAS into one cluster.  0 = no clustering.

    Returns:
        Dict with keys status (one of the STATUS_* values), pas_usage
        ({pas_id: usage}; empty unless status is "quantified"), f_stat
        (best passing pattern; None for single-PAS and skipped
        segments), drop_cov (per PAS, in unique_pas_ids order),
        sum_drop_cov, used_combos, debug_info and unique_pas_ids.
    """
    coverage_arrays = [s["coverage"] for s in subsegments]
    pas_ids = [str(s["pas_id"]) for s in subsegments]
    computed_means = [
        np.mean(cov) if len(cov) > 0 else 0.0 for cov in coverage_arrays
    ]
    unique_pas_ids = [pid for pid in pas_ids if pid != "."]

    # 1) Early exit if all coverage zero
    if all(mu == 0 for mu in computed_means):
        if debug:
            logger.debug(
                "DEBUG: [%s] All subsegment coverages are 0 "
                "→ Assign usage = 0 to all PAS",
                segment_id,
            )
        return _skipped_result(
            STATUS_ZERO_COVERAGE, unique_pas_ids, "All coverages zero."
        )

    # 2) Single-PAS segment: assign usage = 1 only when coverage drops
    # after the PAS.  A flat or rising trailing profile means the PAS is
    # not a genuine usage signal.  Drop = PAS_mean - trailing_mean
    # (consistent with the multi-PAS boundary drop formula).
    if len(unique_pas_ids) == 1:
        pid = unique_pas_ids[0]
        idx = next(i for i, x in enumerate(pas_ids) if x == pid)
        mu = computed_means[idx]
        trailing_covs = [computed_means[j] for j in range(idx + 1, len(pas_ids))]
        trailing_mean = float(np.mean(trailing_covs)) if trailing_covs else 0.0
        if debug:
            logger.debug(
                "DEBUG: [%s] Single PAS '%s', mean_cov=%.3f, "
                "trailing_mean=%.3f",
                segment_id, pid, mu, trailing_mean,
            )
        if mu <= trailing_mean:
            return _skipped_result(
                STATUS_NO_DROP, unique_pas_ids, "Single-PAS segment; no drop."
            )
        drop = mu - trailing_mean
        return {
            "status": STATUS_QUANTIFIED,
            "pas_usage": {pid: 1.0},
            "f_stat": None,
            "drop_cov": [drop],
            "sum_drop_cov": drop,
            "used_combos": [],
            "debug_info": "Single-PAS segment; no F-test.",
            "unique_pas_ids": unique_pas_ids,
        }

    # 3) No PAS at all? skip
    if not unique_pas_ids:
        if debug:
            logger.debug(
                "DEBUG: [%s] No PAS found in this segment, skipping.",
                segment_id,
            )
        return _skipped_result(STATUS_NO_PAS, unique_pas_ids)

    # Extract atlas_rpm and centre positions for each PAS (in PAS order).
    atlas_rpms: list[float] = []
    pas_centers: list = []
    for s in subsegments:
        if str(s["pas_id"]) == ".":
            continue
        ar = s.get("atlas_rpm", 0.0)
        try:
            ar = float(ar)
            if np.isnan(ar):
                ar = 0.0
        except (TypeError, ValueError):
            ar = 0.0
        atlas_rpms.append(ar)

        ps = s.get("pas_start")
        pe = s.get("pas_end")
        try:
            center = (float(ps) + float(pe)) / 2.0
            if np.isnan(center):
                center = None
        except (TypeError, ValueError):
            center = None
        pas_centers.append(center)

    # Build per-PAS slices: slices[k] = coverage indices from after
    # PAS k-1 up to and including PAS k.  tail = indices after last PAS.
    m_orig = len(unique_pas_ids)
    slices: list[list[int]] = []
    current_slice: list[int] = []
    for cov_idx, pid in enumerate(pas_ids):
        current_slice.append(cov_idx)
        if pid != ".":
            slices.append(current_slice)
            current_slice = []
    tail = current_slice

    # Cluster consecutive PAS whose centres are ≤ cluster_distance apart,
    # then merge their slices so the DFS operates on clusters.
    if cluster_distance > 0 and m_orig > 1:
        cluster_id_per_pas = _assign_cluster_ids(pas_centers, cluster_distance)
        n_clusters = cluster_id_per_pas[-1] + 1
        virtual_slices: list[list[int]] = [[] for _ in range(n_clusters)]
        for i, cid in enumerate(cluster_id_per_pas):
            virtual_slices[cid].extend(slices[i])
        slices = virtual_slices
        if debug and n_clusters < m_orig:
            logger.debug(
                "DEBUG: [%s] Clustered %d PAS → %d clusters "
                "(cluster_distance=%d bp)",
                segment_id, m_orig, n_clusters, cluster_distance,
            )
    else:
        cluster_id_per_pas = list(range(m_orig))
        n_clusters = m_orig

    m = n_clusters  # DFS dimensionality = number of clusters

    # 4) Too many clusters? skip
    if m > max_pas_count:
        if debug:
            logger.debug(
                "DEBUG: [%s] Too many clusters (%d); "
                "only segments with %d or fewer are evaluated. Skipping.",
                segment_id, m, max_pas_count,
            )
        return _skipped_result(
            STATUS_TOO_MANY_PAS, unique_pas_ids, {"n_clusters": m}
        )

    # 5) Evaluate every monotone cluster pattern via pruned DFS.
    #
    # slices[k] now holds concatenated coverage indices for all PAS in
    # cluster k.  The DFS explores cut/no-cut at each cluster boundary.
    _concat_cache: dict = {}

    def _group_array(indices):
        if len(indices) == 1:
            return coverage_arrays[indices[0]]
        key = frozenset(indices)
        if key not in _concat_cache:
            _concat_cache[key] = np.concatenate(
                [coverage_arrays[i] for i in indices]
            )
        return _concat_cache[key]

    def _group_mean(indices):
        arr = _group_array(indices)
        return float(np.mean(arr)) if len(arr) > 0 else 0.0

    combos_info = []

    def _dfs(k, g_start, prev_mean, groups, bits):
        """DFS over binary cut/no-cut decisions at each cluster position.

        Prunes any branch where the newly closed group's mean exceeds
        the previous group's mean, cutting off non-monotone sub-trees
        before their F-statistics are computed.

        Args:
            k: Index of the cluster slice currently being considered.
            g_start: Slice index at which the current open group began.
            prev_mean: Mean of the last closed group; float("inf") at
                the root so any first group is accepted.
            groups: Closed groups accumulated so far (mutated in place;
                restored on backtrack).
            bits: Pattern bits accumulated so far (mutated in place;
                restored on backtrack).
        """
        if k == len(slices):
            if not groups:
                return  # all-zeros pattern — skip
            last_group = [i for s in slices[g_start:] for i in s] + tail
            if last_group:
                if _group_mean(last_group) > prev_mean:
                    return  # tail violates monotonicity
            complete = groups + ([last_group] if last_group else [])
            if len(complete) < 2:
                return  # single group — df_between = 0
            all_means = [_group_mean(g) for g in complete]
            group_arrays = [_group_array(g) for g in complete]
            all_covs = np.concatenate(group_arrays)
            overall_mean = float(np.mean(all_covs))
            ss_between = sum(
                len(arr) * (gm - overall_mean) ** 2
                for arr, gm in zip(group_arrays, all_means, strict=True)
            )
            ss_within = sum(
                float(np.sum((arr - gm) ** 2))
                for arr, gm in zip(group_arrays, all_means, strict=True)
            )
            df_b = len(complete) - 1
            df_w = len(all_covs) - len(complete)
            if (
                df_b == 0
                or df_w == 0
                or ss_within == 0
                or np.isnan(ss_within)
                or np.isnan(ss_between)
            ):
                f_stat_val = 0.0
            else:
                f_stat_val = (ss_between / df_b) / (ss_within / df_w)
            if debug:
                logger.debug(
                    "DEBUG: Segment %s pattern %s: f_stat=%.3f",
                    segment_id, tuple(bits), f_stat_val,
                )
            if f_stat_val >= f_stat_threshold:
                combos_info.append((tuple(bits), f_stat_val))
            return

        # Option A: cut at cluster k (bit = 1).
        cut_indices = [i for s in slices[g_start : k + 1] for i in s]
        cut_mean = _group_mean(cut_indices)
        if cut_mean <= prev_mean:
            groups.append(cut_indices)
            bits.append(1)
            _dfs(k + 1, k + 1, cut_mean, groups, bits)
            groups.pop()
            bits.pop()

        # Option B: no cut at cluster k (bit = 0).
        bits.append(0)
        _dfs(k + 1, g_start, prev_mean, groups, bits)
        bits.pop()

    _dfs(0, 0, float("inf"), [], [])

    # 6) If none passed, skip
    if not combos_info:
        if debug:
            logger.debug(
                "DEBUG: [%s] No PAS combinations met the F-stat "
                "threshold; skipping segment.",
                segment_id,
            )
        return _skipped_result(STATUS_BELOW_F_THRESHOLD, unique_pas_ids)

    # 7) Compute the mathematical union (OR of all passing patterns) for
    # debug reporting, then derive the active pattern via greedy monotone
    # accumulation.
    union_pattern = [
        int(any(pat[i] for pat, *_ in combos_info)) for i in range(m)
    ]

    def _reconstruct(
        pattern: list[int],
    ) -> tuple[list[list[int]], list[float], list[float], int]:
        """Reconstruct groups from a cluster-cut pattern, compute drops.

        Args:
            pattern: Per-cluster cut flags (1 = cut after this cluster).

        Returns:
            Tuple of (groups, group_means, cluster_drops, is_monotone).
        """
        grps: list[list[int]] = []
        cur: list[int] = []
        pi = 0
        for ci, pid in enumerate(pas_ids):
            if pid == ".":
                cur.append(ci)
            else:
                cid = cluster_id_per_pas[pi]
                is_last = (
                    pi == m_orig - 1
                    or cluster_id_per_pas[pi + 1] != cid
                )
                cur.append(ci)
                if is_last and pattern[cid] == 1:
                    grps.append(cur)
                    cur = []
                pi += 1
        if cur:
            grps.append(cur)
        g_means = [_group_mean(g) if g else 0.0 for g in grps]
        if len(g_means) >= 2:
            c_drops = [
                g_means[i] - g_means[i + 1]
                for i in range(len(g_means) - 1)
            ]
        else:
            c_drops = [g_means[0]]  # pragma: no cover
        c_drops.append(0.0)
        c_sum = sum(c_drops)
        mono = int(c_sum > 0 and all(d >= 0 for d in c_drops[:-1]))
        return grps, g_means, c_drops, mono

    # Greedy monotone union: process patterns in decreasing F-stat order.
    # Accumulate each pattern's bits into the active union only when the
    # result remains monotone.  A skipped pattern does not end the loop —
    # later patterns with different bits may still be compatible.
    # Because each individual pattern is monotone (DFS guarantee), the
    # first (highest-F) pattern is always accepted.
    active_pattern: list[int] = [0] * m
    for pat, _fval in sorted(
        combos_info, key=lambda x: x[1], reverse=True
    ):
        candidate = [max(active_pattern[i], pat[i]) for i in range(m)]
        if candidate == active_pattern:
            continue  # no new bits to add
        _, _, _, cand_mono = _reconstruct(candidate)
        if cand_mono:
            active_pattern = candidate

    groups, group_means, cluster_drops, final_mono = _reconstruct(
        active_pattern
    )
    _, _, _, orig_union_mono = _reconstruct(union_pattern)

    if debug:
        logger.debug(
            "DEBUG: Segment %s math_union_pattern: %s "
            "(union_monotone=%d)",
            segment_id, union_pattern, orig_union_mono,
        )
        logger.debug(
            "DEBUG: Segment %s selected_pattern (greedy): %s",
            segment_id, active_pattern,
        )
        logger.debug(
            "DEBUG: Segment %s group_means: %s", segment_id, group_means,
        )

    # Map each cut-point cluster to its drop value.
    drop_per_cluster: dict[int, float] = {}
    drop_idx = 0
    for cid, flag in enumerate(active_pattern):
        if flag:
            drop_per_cluster[cid] = cluster_drops[drop_idx]
            drop_idx += 1
        else:
            drop_per_cluster[cid] = 0.0

    # Distribute each cluster's drop to its individual PAS proportionally
    # by atlas_rpm.  Fall back to equal shares when all atlas_rpm = 0.
    drop_per_pas: list[float] = []
    for i, cid in enumerate(cluster_id_per_pas):
        members = [j for j, c in enumerate(cluster_id_per_pas) if c == cid]
        total_atlas = sum(atlas_rpms[j] for j in members)
        weight = (
            atlas_rpms[i] / total_atlas
            if total_atlas > 0
            else 1.0 / len(members)
        )
        drop_per_pas.append(drop_per_cluster[cid] * weight)

    sum_union_drops = sum(drop_per_pas)
    usage_per_pas = [
        (d / sum_union_drops if sum_union_drops > 0 else 0.0)
        for d in drop_per_pas
    ]
    best_f = max(f_val for _, f_val in combos_info)

    logger.debug(
        "DEBUG: Segment %s cluster_drops: %s", segment_id, cluster_drops,
    )
    logger.debug(
        "DEBUG: Segment %s drop_per_pas: %s", segment_id, drop_per_pas,
    )
    logger.debug(
        "DEBUG: Segment %s final_mono: %s", segment_id, final_mono,
    )

    used_combos = [
        {"pattern": list(pat), "f_stat": f_val} for pat, f_val in combos_info
    ]
    debug_info = {
        "threshold": f_stat_threshold,
        "num_kept_combos": len(combos_info),
        "n_original_pas": m_orig,
        "n_clusters": n_clusters,
        "cluster_assignments": cluster_id_per_pas,
        "math_union_pattern": union_pattern,
        "math_union_monotone": orig_union_mono,
        "selected_pattern": active_pattern,
    }
    # No accepted cut, or no positive drop (only possible with an F
    # threshold <= 0 on flat coverage): nothing to quantify.
    if sum_union_drops <= 0:
        result = _skipped_result(STATUS_NO_DROP, unique_pas_ids, debug_info)
        result["used_combos"] = used_combos
        return result
    return {
        "status": STATUS_QUANTIFIED,
        "pas_usage": {
            pid: usage
            for pid, usage in zip(unique_pas_ids, usage_per_pas, strict=True)
        },
        "f_stat": best_f,
        "drop_cov": drop_per_pas,
        "sum_drop_cov": sum_union_drops,
        "used_combos": used_combos,
        "debug_info": debug_info,
        "unique_pas_ids": unique_pas_ids,
    }


def process_segment(
    segment_tuple,
    debug=False,
    max_pas_count=10,
    f_stat_threshold=100,
    cluster_distance=0,
):
    """Evaluate PAS usage patterns for one segment.

    Intended for ProcessPoolExecutor workers; accepts plain dicts to
    avoid DataFrame pickling overhead.

    Args:
        segment_tuple: (segment_id, subsegments) pair.
        debug: Forwarded to evaluate_all_pas_usage_patterns.
        max_pas_count: Forwarded to evaluate_all_pas_usage_patterns.
        f_stat_threshold: Forwarded to evaluate_all_pas_usage_patterns.
        cluster_distance: Forwarded to evaluate_all_pas_usage_patterns.

    Returns:
        (segment_id, subsegments, result) triple.
    """
    segment_id, subsegments = segment_tuple
    result = evaluate_all_pas_usage_patterns(
        subsegments,
        segment_id,
        debug=debug,
        max_pas_count=max_pas_count,
        f_stat_threshold=f_stat_threshold,
        cluster_distance=cluster_distance,
    )
    return segment_id, subsegments, result


def _read_coverage_batch(batch, bw_pos_path, bw_neg_path):
    """Read BigWig coverage for a batch of sub-segment rows.

    Opens strand-specific handles once, reads coverage for each row,
    then closes. Safe for ThreadPoolExecutor workers (each thread owns
    its handles; BigWig reads release the GIL).

    Args:
        batch: Iterable of namedtuples with gene_id, segment_id,
            subsegment_id, chrom, start, end, strand, pas_id fields.
        bw_pos_path: Path to the positive-strand BigWig file.
        bw_neg_path: Path to the negative-strand BigWig file.

    Returns:
        List of dicts with gene_id, segment_id, subsegment_id, pas_id,
        mean_cov, coverage.
    """
    bw_pos = pyBigWig.open(bw_pos_path)
    bw_neg = pyBigWig.open(bw_neg_path)
    rows_out = []
    for row in batch:
        chrom = row.chrom
        start = row.start
        end = row.end
        strand = row.strand
        bw = bw_pos if strand == "+" else bw_neg
        try:
            coverage = bw.values(chrom, start, end, numpy=True)
            coverage = np.nan_to_num(coverage, nan=0.0)
        except RuntimeError:
            coverage = np.array([])

        mean_cov = np.nanmean(coverage) if len(coverage) > 0 else 0.0
        rows_out.append(
            {
                "gene_id": row.gene_id,
                "segment_id": row.segment_id,
                "subsegment_id": row.subsegment_id,
                "pas_id": row.pas_id,
                "mean_cov": mean_cov,
                "coverage": coverage,
            }
        )
    bw_pos.close()
    bw_neg.close()
    return rows_out


def _mp_context():
    """Multiprocessing context for the F-statistic worker pool.

    Returns:
        A "forkserver" context on platforms that support it (Linux,
        macOS), otherwise the platform default.
    """
    if "forkserver" in multiprocessing.get_all_start_methods():
        return multiprocessing.get_context("forkserver")
    return multiprocessing.get_context()  # pragma: no cover


# Columns of the per-PAS usage table and the per-segment table returned by
# CalculateCoverages.evaluate_pas_usage_models.
USAGE_COLUMNS = [
    "gene_id",
    "segment_id",
    "subsegment_id",
    "pas_id",
    "mean_cov",
    "drop_cov",
    "sum_drop_cov",
    "observed_usage",
    "f_stat",
]
SEGMENT_COLUMNS = ["segment_id", "n_pas", "status", "f_stat", "sum_drop_cov"]


class CalculateCoverages:
    """Compute per-sub-segment coverage metrics and PAS usage fractions.

    Reads strand-specific BigWig tracks and evaluates PAS usage models via
    monotone ANOVA F-statistics.

    Attributes:
        coverage_bw_pos: Path to the positive-strand BigWig file.
        coverage_bw_neg: Path to the negative-strand BigWig file.
        f_stat_threshold: Default F-statistic threshold for run().
    """

    def __init__(
        self,
        coverage_bw_pos,
        coverage_bw_neg,
        f_stat_threshold=100,
    ):
        """Args:
            coverage_bw_pos: Path to the positive-strand BigWig file.
            coverage_bw_neg: Path to the negative-strand BigWig file.
            f_stat_threshold: Default minimum F-statistic for run().
        """
        self.coverage_bw_pos = coverage_bw_pos
        self.coverage_bw_neg = coverage_bw_neg
        self.f_stat_threshold = f_stat_threshold

    def check_bigwig_chroms(self, subsegments_df):
        """Check that segment chromosomes exist in the strand's BigWig.

        Coverage on a chromosome missing from the BigWig is read as 0,
        which would silently zero out every PAS on it, so mismatches are
        reported: a warning if some chromosomes are missing, an error if
        none of them is present (e.g. "chr1" vs "1" naming).

        Args:
            subsegments_df: DataFrame with chrom and strand columns.

        Raises:
            ValueError: If no chromosome of a strand's segments occurs
                in that strand's BigWig.
        """
        for strand, path in (
            ("+", self.coverage_bw_pos),
            ("-", self.coverage_bw_neg),
        ):
            needed = set(
                subsegments_df.loc[
                    subsegments_df["strand"] == strand, "chrom"
                ].astype(str)
            )
            if not needed:
                continue
            bw = pyBigWig.open(path)
            bw_chroms = set(bw.chroms() or {})
            bw.close()
            missing = needed - bw_chroms
            if missing == needed:
                raise ValueError(
                    f"None of the {len(needed)} chromosome(s) with "
                    f"'{strand}'-strand segments (e.g. "
                    f"{', '.join(sorted(needed)[:3])}) occurs in {path} "
                    f"(e.g. {', '.join(sorted(bw_chroms)[:3])}). Check "
                    "the naming convention (e.g. 'chr1' vs '1')."
                )
            if missing:
                logger.warning(
                    "%d of %d chromosome(s) with '%s'-strand segments are "
                    "absent from %s (e.g. %s); coverage there is read as "
                    "0.",
                    len(missing), len(needed), strand, path,
                    ", ".join(sorted(missing)[:3]),
                )

    def calculate_coverage_metrics(self, subsegments_df, n_threads=1):
        """Read BigWig coverage for every sub-segment.

        When n_threads > 1, splits work across threads (BigWig reads
        release the GIL, so threads provide real I/O parallelism).

        Args:
            subsegments_df: DataFrame with gene_id, segment_id,
                subsegment_id, chrom, start, end, strand, pas_id.
            n_threads: Number of threads (1 = sequential).

        Returns:
            DataFrame with one row per sub-segment and columns gene_id,
            segment_id, subsegment_id, pas_id, mean_cov, coverage.
        """
        self.check_bigwig_chroms(subsegments_df)
        rows = list(subsegments_df.itertuples(index=False))

        if n_threads <= 1:
            return pd.DataFrame(
                _read_coverage_batch(
                    rows, self.coverage_bw_pos, self.coverage_bw_neg
                )
            )

        # Split rows into n_threads chunks; submit each to a thread.
        chunk_size = max(1, (len(rows) + n_threads - 1) // n_threads)
        chunks = [
            rows[i : i + chunk_size] for i in range(0, len(rows), chunk_size)
        ]
        all_rows = []
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=n_threads
        ) as executor:
            futures = [
                executor.submit(
                    _read_coverage_batch,
                    chunk,
                    self.coverage_bw_pos,
                    self.coverage_bw_neg,
                )
                for chunk in chunks
            ]
            for fut in futures:  # iterate in submission order → stable output
                all_rows.extend(fut.result())
        return pd.DataFrame(all_rows)

    def evaluate_pas_usage_models(
        self,
        raw_cov_df,
        output_tsv_debug=None,
        n_procs=16,
        max_pas_count=10,
        f_stat_threshold=100,
        debug=False,
        cluster_distance=0,
    ):
        """Evaluate PAS usage patterns across all segments.

        Groups sub-segments by segment_id and runs
        evaluate_all_pas_usage_patterns on each. When n_procs > 1,
        dispatches to a ProcessPoolExecutor; groups are converted to
        dicts first to reduce pickle overhead.

        Args:
            raw_cov_df: DataFrame from calculate_coverage_metrics.
            output_tsv_debug: Optional path to write a JSON debug dump.
            n_procs: Number of worker processes.
            max_pas_count: Skip segments with more clusters than this.
            f_stat_threshold: Minimum F-statistic to retain a pattern.
            debug: Emit verbose per-pattern debug log messages.
            cluster_distance: Forwarded to evaluate_all_pas_usage_patterns.

        Returns:
            (usage_df, segment_df) tuple. usage_df has one row per PAS
            of every "quantified" segment (columns USAGE_COLUMNS);
            segment_df has one row per segment (columns
            SEGMENT_COLUMNS), whatever its status.
        """
        grouped = [
            (seg_id, grp.to_dict("records"))
            for seg_id, grp in raw_cov_df.groupby("segment_id", sort=False)
        ]
        func = partial(
            process_segment,
            debug=debug,
            max_pas_count=max_pas_count,
            f_stat_threshold=f_stat_threshold,
            cluster_distance=cluster_distance,
        )
        if n_procs > 1:
            # Fork is unsafe once threads exist (BigWig reader pool, BLAS),
            # so use the forkserver start method where available.
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=n_procs, mp_context=_mp_context()
            ) as executor:
                results = list(executor.map(func, grouped))
        else:
            results = [func(g) for g in grouped]

        usage_rows = []
        segment_rows = []
        debug_rows = []
        for segment_id, subsegments, result in results:
            segment_rows.append(
                {
                    "segment_id": segment_id,
                    "n_pas": len(result["unique_pas_ids"]),
                    "status": result["status"],
                    "f_stat": result["f_stat"],
                    "sum_drop_cov": result["sum_drop_cov"],
                }
            )
            debug_rows.append(
                {
                    "segment_id": segment_id,
                    "status": result["status"],
                    "used_combos": result["used_combos"],
                    "debug_info": result["debug_info"],
                }
            )
            uids = result["unique_pas_ids"]
            for pid, usage in result["pas_usage"].items():
                s = next(s for s in subsegments if str(s["pas_id"]) == pid)
                usage_rows.append(
                    {
                        "gene_id": s["gene_id"],
                        "segment_id": segment_id,
                        "subsegment_id": s["subsegment_id"],
                        "pas_id": pid,
                        "mean_cov": s["mean_cov"],
                        "drop_cov": result["drop_cov"][uids.index(pid)],
                        "sum_drop_cov": result["sum_drop_cov"],
                        "observed_usage": usage,
                        "f_stat": result["f_stat"],
                    }
                )

        if output_tsv_debug:
            with open(output_tsv_debug, "w") as fh:
                json.dump(debug_rows, fh, indent=4, default=json_serial)

        usage_df = pd.DataFrame(usage_rows).reindex(columns=USAGE_COLUMNS)
        segment_df = pd.DataFrame(segment_rows).reindex(
            columns=SEGMENT_COLUMNS
        )
        return usage_df, segment_df

    def run(
        self,
        subsegments_df,
        output_debug_json=None,
        n_threads=1,
        max_pas_count=10,
        f_stat_threshold=None,
        debug=False,
        cluster_distance=0,
    ):
        """Run the full coverage and PAS usage pipeline.

        Computes coverage metrics and evaluates PAS usage models. Returns
        a slimmed coverage table (coverage arrays dropped) alongside the
        usage DataFrame.

        Args:
            subsegments_df: Sub-segment coordinate table.
            output_debug_json: Optional path for a JSON debug dump.
            n_threads: Threads for BigWig reading and F-stat workers.
            max_pas_count: Skip segments with more clusters than this.
            f_stat_threshold: F-statistic threshold; falls back to
                self.f_stat_threshold when None.
            debug: Emit verbose per-pattern debug log messages.
            cluster_distance: Maximum centre-to-centre distance (bp) to
                merge consecutive PAS into one cluster for ANOVA.
                0 = no clustering.

        Returns:
            (raw_cov_slim, usage_df, segment_df) tuple; see
            evaluate_pas_usage_models for the last two.
        """
        start_time = time.time()

        # Step 1: initial coverage metrics
        logger.info("Step 1: Calculating initial coverage metrics...")
        raw_cov_df = self.calculate_coverage_metrics(
            subsegments_df, n_threads=n_threads
        )

        # Merge PAS coordinates and atlas_rpm so the DFS can cluster PAS
        # and distribute within-cluster drops proportionally.
        coord_cols = [
            c for c in ("pas_start", "pas_end", "atlas_rpm")
            if c in subsegments_df.columns
        ]
        if coord_cols:
            raw_cov_df = raw_cov_df.merge(
                subsegments_df[["subsegment_id"] + coord_cols]
                .drop_duplicates("subsegment_id"),
                on="subsegment_id",
                how="left",
            )

        # Step 2: PAS usage via F-statistics
        if cluster_distance > 0:
            logger.info(
                "Step 2: Evaluating PAS usage models via F-statistics "
                "(clustering PAS within %d bp)...",
                cluster_distance,
            )
        else:
            logger.info(
                "Step 2: Evaluating PAS usage models via F-statistics..."
            )
        thr = (
            f_stat_threshold
            if f_stat_threshold is not None
            else self.f_stat_threshold
        )
        usage_df, segment_df = self.evaluate_pas_usage_models(
            raw_cov_df,
            output_debug_json,
            n_procs=n_threads,
            max_pas_count=max_pas_count,
            f_stat_threshold=thr,
            debug=debug,
            cluster_distance=cluster_distance,
        )

        # Return a slimmed raw-coverage table (no large coverage arrays)
        # for callers that need per-subsegment mean coverage (e.g. BigWig
        # writing).  Drop the array column before freeing the full frame.
        raw_cov_slim = raw_cov_df.drop(columns=["coverage"], errors="ignore")
        del raw_cov_df

        end_time = time.time()
        logger.info("PAS usage evaluation complete.")
        logger.info("Total runtime: %.2f seconds", end_time - start_time)

        return raw_cov_slim, usage_df, segment_df
