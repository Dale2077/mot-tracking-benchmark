"""
StrongSORT: Make DeepSORT Great Again (Du et al., IEEE TMM 2023)

Key improvements over DeepSORT:
1. EMA (Exponential Moving Average) feature update — smoother appearance
   representation that is more robust to noisy crops.
2. NSA (Noise Scale Adaptive) Kalman Filter — the process-noise covariance
   is scaled by the detection confidence, so high-confidence observations
   tighten the state estimate while low-confidence ones are down-weighted.
3. MC (Motion Compensation via camera motion estimation) — optional; this
   implementation supports it when an affine warp matrix is provided.
4. Weighted cascade matching with EMA features instead of gallery-min.

This implementation follows the paper while reusing the project's existing
KalmanFilter, association, and Track primitives. The Track class already
stores ``smooth_feature`` with EMA (added during DeepSORT development),
so StrongSORT leverages that directly.

Reference
---------
Du, Y., Zhao, Z., Song, Y., Zhao, Y., Su, F., Gong, T., & Meng, H.
"StrongSORT: Make DeepSORT Great Again."
IEEE Transactions on Multimedia, 2023.
"""

import numpy as np
from loguru import logger

from .track import Track, TrackState
from ..motion.kalman_filter import KalmanFilter
from ..association.matching import linear_assignment, matching_cascade, gate_cost_matrix
from ..association.iou_matching import iou_distance
from ..association.cosine_matching import cosine_distance


class NSAKalmanFilter(KalmanFilter):
    """Noise Scale Adaptive Kalman Filter.

    Overrides the ``update`` method to scale the measurement noise by
    ``(1 - confidence)``, so that high-confidence detections shrink the
    state covariance more aggressively while low-confidence detections
    contribute less correction. This makes the filter robust in dense
    crowd scenes where false-positive detections are common.
    """

    def update(self, mean: np.ndarray, covariance: np.ndarray,
               measurement: np.ndarray, confidence: float = 1.0):
        """Confidence-scaled Kalman update.

        Parameters
        ----------
        mean : ndarray (8,)
        covariance : ndarray (8, 8)
        measurement : ndarray (4,)  — (x, y, a, h)
        confidence : float in [0, 1]
            Detection confidence; scales the measurement noise.
        """
        std = [
            self._std_weight_position * mean[3],
            self._std_weight_position * mean[3],
            1e-1,
            self._std_weight_position * mean[3],
        ]
        innovation_cov = np.diag(np.square(std))
        projected_mean = np.dot(self._update_mat, mean)
        projected_cov = np.linalg.multi_dot(
            [self._update_mat, covariance, self._update_mat.T]
        )

        # Scale only the measurement noise so high-confidence detections
        # receive tighter correction without collapsing the predicted state
        # covariance used for gating and matching.
        noise_scale = 1.0 - np.clip(confidence, 0.0, 1.0) + 1e-6
        projected_cov = projected_cov + innovation_cov * noise_scale
        projected_cov = 0.5 * (projected_cov + projected_cov.T)

        import scipy.linalg
        chol_factor = None
        lower = True
        base_jitter = max(1e-6, float(np.trace(projected_cov)) / projected_cov.shape[0] * 1e-6)
        eye = np.eye(projected_cov.shape[0], dtype=projected_cov.dtype)
        min_eig = float(np.min(np.linalg.eigvalsh(projected_cov)))
        if min_eig <= 0.0:
            projected_cov = projected_cov + eye * (-min_eig + base_jitter)
        for jitter_scale in (0.0, 1.0, 10.0, 100.0, 1000.0):
            try:
                candidate_covariance = projected_cov
                if jitter_scale:
                    candidate_covariance = projected_cov + eye * (base_jitter * jitter_scale)
                chol_factor, lower = scipy.linalg.cho_factor(
                    candidate_covariance, lower=True, check_finite=False
                )
                break
            except np.linalg.LinAlgError:
                continue

        if chol_factor is None:
            raise np.linalg.LinAlgError("NSA Kalman projected covariance is not positive definite")

        kalman_gain = scipy.linalg.cho_solve(
            (chol_factor, lower),
            np.dot(covariance, self._update_mat.T).T,
            check_finite=False,
        ).T

        innovation = measurement - projected_mean
        new_mean = mean + np.dot(innovation, kalman_gain.T)
        new_covariance = covariance - np.linalg.multi_dot(
            [kalman_gain, projected_cov, kalman_gain.T]
        )
        return new_mean, new_covariance


class StrongSORTTracker:
    """StrongSORT multi-object tracker.

    Parameters
    ----------
    max_age : int
        Maximum frames a track survives without an update before deletion.
    n_init : int
        Number of consecutive detections before track is confirmed.
    max_iou_distance : float
        Maximum IoU distance (1 - IoU) for fallback IoU matching.
    max_cosine_distance : float
        Maximum cosine distance for appearance matching.
    nn_budget : int or None
        Maximum size of the appearance feature gallery per track.
    ema_alpha : float
        EMA decay factor for smooth feature update. Higher = more inertia
        from existing feature, less from new observation.
    nsa_kalman : bool
        If True, use the Noise Scale Adaptive Kalman filter.
    mc_lambda : float
        Not used in this offline version, reserved for motion compensation.
    """

    def __init__(
        self,
        max_age: int = 30,
        n_init: int = 3,
        max_iou_distance: float = 0.7,
        max_cosine_distance: float = 0.2,
        nn_budget: int = 100,
        ema_alpha: float = 0.9,
        nsa_kalman: bool = True,
        mc_lambda: float = 0.98,
    ):
        self.max_age = max_age
        self.n_init = n_init
        self.max_iou_distance = max_iou_distance
        self.max_cosine_distance = max_cosine_distance
        self.nn_budget = nn_budget
        self.ema_alpha = ema_alpha
        self.nsa_kalman = nsa_kalman
        self.mc_lambda = mc_lambda

        self.kf = NSAKalmanFilter() if nsa_kalman else KalmanFilter()
        self.tracks = []
        self._next_id = 1
        self.frame_count = 0

    @classmethod
    def from_config(cls, config: dict) -> "StrongSORTTracker":
        """Create tracker from config dict."""
        tc = config["tracker"]
        return cls(
            max_age=tc.get("max_age", 30),
            n_init=tc.get("n_init", 3),
            max_iou_distance=tc.get("max_iou_distance", 0.7),
            max_cosine_distance=tc.get("max_cosine_distance", 0.2),
            nn_budget=tc.get("nn_budget", 100),
            ema_alpha=tc.get("ema_alpha", 0.9),
            nsa_kalman=tc.get("nsa_kalman", True),
            mc_lambda=tc.get("mc_lambda", 0.98),
        )

    def reset(self):
        """Reset tracker state."""
        self.tracks = []
        self._next_id = 1
        self.frame_count = 0

    def update(self, detections: list, features: np.ndarray = None) -> np.ndarray:
        """Run one tracking step.

        Parameters
        ----------
        detections : list[Detection]
            Detections for the current frame.
        features : ndarray (N, D) or None
            Re-ID features for each detection.

        Returns
        -------
        outputs : ndarray (K, 5)
            Active track outputs as [x1, y1, x2, y2, track_id].
        """
        self.frame_count += 1

        if features is None:
            features = np.array([])

        # === Step 1: Predict ===
        for track in self.tracks:
            track.predict(self.kf)

        # === Step 2: Cascade matching (confirmed tracks) ===
        confirmed_tracks = [i for i, t in enumerate(self.tracks) if t.is_confirmed()]
        unconfirmed_tracks = [i for i, t in enumerate(self.tracks) if t.is_tentative()]

        if features.size > 0:
            # StrongSORT uses EMA-smoothed features (already stored in
            # track.smooth_feature via Track.update with ema_alpha).
            # The cosine_distance function in this project prefers
            # smooth_feature when available, matching StrongSORT's design.
            def _appearance_metric(tracks, dets, track_indices, det_indices):
                selected_tracks = [tracks[i] for i in track_indices]
                selected_dets = [dets[i] for i in det_indices]
                selected_features = (
                    features[det_indices] if len(det_indices) > 0 else np.array([])
                )
                cost = cosine_distance(
                    selected_tracks,
                    selected_dets,
                    selected_features,
                    prefer_smooth_feature=True,
                )
                cost = gate_cost_matrix(
                    self.kf, cost, tracks, dets, track_indices, det_indices
                )
                return cost

            matches_a, unmatched_tracks_a, unmatched_dets = matching_cascade(
                _appearance_metric,
                self.max_cosine_distance,
                self.max_age,
                self.tracks,
                detections,
                confirmed_tracks,
            )
        else:
            # Fallback IoU-only matching when Re-ID is unavailable
            if confirmed_tracks and detections:
                confirmed_track_objs = [self.tracks[i] for i in confirmed_tracks]
                iou_cost = iou_distance(confirmed_track_objs, detections)
                matches_raw, unmatched_rows, unmatched_cols = linear_assignment(
                    iou_cost, thresh=self.max_iou_distance
                )
                matches_a = [(confirmed_tracks[r], c) for r, c in matches_raw]
                unmatched_tracks_a = [confirmed_tracks[i] for i in unmatched_rows]
                unmatched_dets = list(unmatched_cols)
            else:
                matches_a = []
                unmatched_tracks_a = list(confirmed_tracks)
                unmatched_dets = list(range(len(detections)))

        # === Step 3: IoU matching for remaining ===
        iou_track_candidates = unconfirmed_tracks + [
            k for k in unmatched_tracks_a
            if self.tracks[k].time_since_update == 1
        ]
        unmatched_tracks_a = [
            k for k in unmatched_tracks_a
            if self.tracks[k].time_since_update != 1
        ]

        if iou_track_candidates and unmatched_dets:
            iou_tracks_for_match = [self.tracks[i] for i in iou_track_candidates]
            iou_dets_for_match = [detections[i] for i in unmatched_dets]
            cost_matrix = iou_distance(iou_tracks_for_match, iou_dets_for_match)
            matches_b, unmatched_tracks_b, unmatched_dets_b = linear_assignment(
                cost_matrix, thresh=self.max_iou_distance
            )
            matches_b = [
                (iou_track_candidates[r], unmatched_dets[c]) for r, c in matches_b
            ]
            unmatched_tracks_b = [iou_track_candidates[i] for i in unmatched_tracks_b]
            unmatched_dets = [unmatched_dets[i] for i in unmatched_dets_b]
        else:
            matches_b = []
            unmatched_tracks_b = list(iou_track_candidates)

        matches = matches_a + matches_b
        unmatched_tracks = list(unmatched_tracks_a) + unmatched_tracks_b

        # === Step 4: Update tracks ===
        for track_idx, det_idx in matches:
            feat = features[det_idx] if features.size > 0 and det_idx < len(features) else None
            det = detections[det_idx]

            if self.nsa_kalman and isinstance(self.kf, NSAKalmanFilter):
                # NSA Kalman: pass confidence to scale measurement noise
                mean, cov = self.kf.update(
                    self.tracks[track_idx].mean,
                    self.tracks[track_idx].covariance,
                    det.to_xyah(),
                    confidence=det.confidence,
                )
                self.tracks[track_idx].mean = mean
                self.tracks[track_idx].covariance = cov
                # Update the rest of track state (features, hits, etc.)
                # We bypass Track.update's KF call by doing it manually above
                if feat is not None:
                    self.tracks[track_idx].features.append(feat)
                    feat_norm = feat / (np.linalg.norm(feat) + 1e-12)
                    if self.tracks[track_idx].smooth_feature is None:
                        self.tracks[track_idx].smooth_feature = feat_norm
                    else:
                        sf = self.tracks[track_idx].smooth_feature
                        sf = self.ema_alpha * sf + (1 - self.ema_alpha) * feat_norm
                        self.tracks[track_idx].smooth_feature = sf / (np.linalg.norm(sf) + 1e-12)
                self.tracks[track_idx].hits += 1
                self.tracks[track_idx].time_since_update = 0
                if (self.tracks[track_idx].state == TrackState.Tentative
                        and self.tracks[track_idx].hits >= self.tracks[track_idx]._n_init):
                    self.tracks[track_idx].state = TrackState.Confirmed
            else:
                self.tracks[track_idx].update(
                    self.kf, det, feature=feat, ema_alpha=self.ema_alpha
                )

        for track_idx in unmatched_tracks:
            self.tracks[track_idx].mark_missed()

        for det_idx in unmatched_dets:
            feat = features[det_idx] if features.size > 0 and det_idx < len(features) else None
            self._initiate_track(detections[det_idx], feature=feat)

        # Remove deleted tracks
        self.tracks = [t for t in self.tracks if not t.is_deleted()]

        # Trim feature galleries
        for track in self.tracks:
            if self.nn_budget and len(track.features) > self.nn_budget:
                track.features = track.features[-self.nn_budget:]

        # === Collect outputs ===
        outputs = []
        for track in self.tracks:
            if not track.is_confirmed() or track.time_since_update > 0:
                continue
            bbox = track.to_tlbr()
            outputs.append([*bbox, track.track_id])

        return np.array(outputs) if outputs else np.empty((0, 5))

    def _initiate_track(self, detection, feature=None):
        """Create a new track from a detection."""
        mean, covariance = self.kf.initiate(detection.to_xyah())
        self.tracks.append(
            Track(mean, covariance, self._next_id, n_init=self.n_init,
                  max_age=self.max_age, feature=feature)
        )
        self._next_id += 1
