"""Alarm onset extraction from multivariate process data."""

import numpy as np


def first_alarm_times(dev, threshold, delta_t):
    """First threshold crossing per variable.

    Parameters
    ----------
    dev : (T, n) array of absolute standardised deviations.
    threshold : scalar or (n,) array.
    delta_t : sampling interval.

    Returns
    -------
    (n,) array of onset times (index * delta_t), np.inf where no alarm occurs.
    """
    dev = np.asarray(dev, float)
    thr = np.broadcast_to(np.asarray(threshold, float), (dev.shape[1],))
    above = dev > thr[None, :]
    fired = above.any(axis=0)
    return np.where(fired, above.argmax(axis=0) * float(delta_t), np.inf)


def onset_times(X, mu, sigma, threshold, delta_t):
    """First alarm times of raw data X (T, n) given baseline mean and std."""
    return first_alarm_times(np.abs((X - mu) / sigma), threshold, delta_t)
