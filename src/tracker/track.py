"""Track data structure and lifecycle management."""

import numpy as np


class TrackState:
    Tentative = 1
    Confirmed = 2
    Deleted = 3


class Track:
    """A single tracked object with Kalman filter state.

    Parameters
    ----------
    mean : ndarray
        Initial state mean vector (8-dimensional).
    covariance : ndarray
        Initial state covariance matrix (8x8).
    track_id : int
        Unique track identifier.
    n_init : int
        Number of consecutive hits before the track is confirmed.
    max_age : int
        Maximum number of missed frames before deletion.
    feature : ndarray or None
        Initial appearance feature vector.
    """

    def __init__(self, mean, covariance, track_id: int, n_init: int, max_age: int, feature=None):
        self.mean = mean
        self.covariance = covariance
        self.track_id = track_id
        self.hits = 1
        self.age = 1
        self.time_since_update = 0
        self.state = TrackState.Tentative
        self.features = []
        if feature is not None:
            self.features.append(feature)
        self._n_init = n_init
        self._max_age = max_age

    def to_tlwh(self) -> np.ndarray:
        """Get current position in (top-left x, top-left y, w, h) format."""
        ret = self.mean[:4].copy()
        ret[2] *= ret[3]       # width = aspect_ratio * height
        ret[:2] -= ret[2:] / 2  # top-left = center - size/2
        return ret

    def to_tlbr(self) -> np.ndarray:
        """Get current position in (x1, y1, x2, y2) format."""
        ret = self.to_tlwh()
        ret[2:] = ret[:2] + ret[2:]
        return ret

    def predict(self, kf):
        """Propagate the state distribution to the current time step using KF prediction."""
        self.mean, self.covariance = kf.predict(self.mean, self.covariance)
        self.age += 1
        self.time_since_update += 1

    def update(self, kf, detection, feature=None):
        """Perform Kalman filter measurement update and optionally store feature.

        Parameters
        ----------
        kf : KalmanFilter
        detection : Detection
        feature : ndarray or None
        """
        self.mean, self.covariance = kf.update(
            self.mean, self.covariance, detection.to_xyah()
        )
        if feature is not None:
            self.features.append(feature)
            # Keep only the most recent features (nn_budget)
            if len(self.features) > 100:
                self.features = self.features[-100:]
        self.hits += 1
        self.time_since_update = 0
        if self.state == TrackState.Tentative and self.hits >= self._n_init:
            self.state = TrackState.Confirmed

    def mark_missed(self):
        """Mark this track as missed (no association at current time step)."""
        if self.state == TrackState.Tentative:
            self.state = TrackState.Deleted
        elif self.time_since_update > self._max_age:
            self.state = TrackState.Deleted

    def is_tentative(self) -> bool:
        return self.state == TrackState.Tentative

    def is_confirmed(self) -> bool:
        return self.state == TrackState.Confirmed

    def is_deleted(self) -> bool:
        return self.state == TrackState.Deleted
