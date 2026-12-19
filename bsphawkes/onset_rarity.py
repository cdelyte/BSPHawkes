"""Onset Rarity Score (ORS) and Ordered Onset Rarity (OOR).

Under normal operation each variable alarms spontaneously. A variable that
rarely alarms in fault-free operation, yet alarms early in an incident, is
strong evidence of being the fault origin. The onset rarity of variable j is

    s_j = -log P_ff(T_j <= t_j),

where T_j is the spontaneous first-alarm time under fault-free operation and
t_j the observed onset. All probabilities are estimated from fault-free data.
"""

import numpy as np

from .alarms import first_alarm_times


class OnsetRarity:
    """Fault-free model of spontaneous first-alarm times.

    Parameters
    ----------
    estimator : {'exp', 'emp'}
        'exp' fits an exponential first-alarm clock per variable,
        P = 1 - exp(-mu_j t). 'emp' uses the empirical fault-free CDF of
        first-alarm times.
    prior_events : float
        Pseudo-count that keeps probabilities away from zero for variables
        that never alarm in fault-free data.
    """

    def __init__(self, estimator="exp", prior_events=0.5):
        if estimator not in ("exp", "emp"):
            raise ValueError("estimator must be 'exp' or 'emp'")
        self.estimator = estimator
        self.prior_events = prior_events

    def fit(self, X_ff_runs, mu, sigma, threshold, delta_t, start_idx=0):
        """Fit on fault-free runs.

        Parameters
        ----------
        X_ff_runs : (R, T, n) fault-free runs.
        mu, sigma : (n,) baseline mean and standard deviation.
        threshold : alarm threshold in standard deviations (scalar or (n,)).
        delta_t : sampling interval.
        start_idx : first sample used, aligning the fault-free clock with
            the start of the faulty observation window.
        """
        X = np.asarray(X_ff_runs, float)[:, start_idx:, :]
        onsets = np.stack([first_alarm_times(np.abs((X[r] - mu) / sigma), threshold, delta_t)
                           for r in range(X.shape[0])])
        return self.fit_onsets(onsets, delta_t, X.shape[1] * float(delta_t))

    def fit_onsets(self, ff_onsets, delta_t, T_window):
        """Fit from precomputed fault-free first-alarm times (R, n), np.inf where none."""
        self.ff_onsets = np.asarray(ff_onsets, float)
        self.R = self.ff_onsets.shape[0]
        self.delta_t = float(delta_t)
        self.T_window = float(T_window)
        alarmed = np.isfinite(self.ff_onsets)
        self.n_alarm = alarmed.sum(axis=0)
        exposure = np.where(alarmed, self.ff_onsets, self.T_window).sum(axis=0)
        self.mu = (self.n_alarm + self.prior_events) / (np.maximum(exposure, 1e-9) + self.T_window)
        return self

    def prob_by(self, t):
        """P_ff(spontaneous first alarm <= t) per variable; t has shape (n,)."""
        t = np.asarray(t, float)
        if self.estimator == "exp":
            return 1.0 - np.exp(-self.mu * t)
        count = (self.ff_onsets <= t[None, :]).sum(axis=0)
        return np.clip((count + self.prior_events) / (self.R + 1.0), 1e-12, 1.0)

    def score(self, onset):
        """Onset Rarity Score s_j; -inf for variables that do not alarm.

        An alarm in the first sample (t = 0) is evaluated at half a sample.
        """
        onset = np.asarray(onset, float)
        alarmed = np.isfinite(onset)
        t = np.where(onset > 0, onset, 0.5 * self.delta_t)
        p = np.clip(self.prob_by(t), 1e-300, 1.0)
        return np.where(alarmed, -np.log(p), -np.inf)

    def ordered_score(self, onset):
        """Ordered Onset Rarity: s_j minus the rarity of all strictly earlier alarms.

        If j is the origin, every alarm before t_j must be spontaneous, so
        their rarity counts against j. Same-sample alarms are not penalised
        because their order is unobserved.
        """
        onset = np.asarray(onset, float)
        s = self.score(onset)
        alarmed = np.isfinite(onset)
        earlier = alarmed[None, :] & (onset[None, :] < onset[:, None])
        penalty = np.where(earlier, np.where(alarmed, s, 0.0)[None, :], 0.0).sum(axis=1)
        return np.where(alarmed, s - penalty, -np.inf)
