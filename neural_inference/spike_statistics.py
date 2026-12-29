"""Summary statistics of spike trains, and criteria that use them to separate ramp from step."""

import numpy as np
from scipy.stats import skew


def psth(spikes, dt, bin_size):
    """Trial-averaged firing rate (Hz), pooled into bins of bin_size timesteps."""
    Ntrials, T = spikes.shape
    nbins = T // bin_size
    binned = np.zeros((Ntrials, nbins))
    for b in range(nbins):
        binned[:, b] = spikes[:, b*bin_size:(b+1)*bin_size].sum(axis=1)
    rate = binned.mean(axis=0) / (bin_size * dt)
    t = np.arange(nbins) * bin_size
    return rate, t


def fano(spikes, bin_size=50):
    """Fano factor (var/mean of spike counts across trials) per time bin.

    Estimating a variance needs more samples per bin than estimating a mean, so
    the default bins are wide (50 timesteps = 100 ms at T = 500).
    """
    Ntrials, T = spikes.shape
    nbins = T // bin_size
    binned = np.zeros((Ntrials, nbins))
    for b in range(nbins):
        binned[:, b] = spikes[:, b*bin_size:(b+1)*bin_size].sum(axis=1)
    mean = binned.mean(axis=0)
    var  = binned.var(axis=0)
    ff = np.where(mean > 0, var / mean, np.nan)        # guard against empty bins
    t = np.arange(nbins) * bin_size
    return ff, t


# Criteria for telling the models apart. A high score suggests the step model.

def fano_sharpness(spikes, bin_size=50):
    """Criterion 1: peak of the Fano factor over its mean (large for a localised step peak)."""
    ff, _ = fano(spikes, bin_size)
    return ff.max() / ff.mean()


def fano_max_slope(spikes, bin_size=50):
    """Criterion 2: largest bin-to-bin change in F(t) (large for steep step edges)."""
    ff, _ = fano(spikes, bin_size)
    return np.max(np.abs(np.diff(ff)))


def midtrial_skewness(spikes, bin_size=50):
    """Criterion 3: skewness of the spike counts across trials, averaged over mid-trial bins.

    Mid-trial, the step model is a mixture of jumped and not-yet-jumped trials
    (lopsided counts). The ramp model has a smoother spread of rates (more
    symmetric counts).
    """
    Ntrials, T = spikes.shape
    nbins = T // bin_size
    binned = np.zeros((Ntrials, nbins))
    for b in range(nbins):
        binned[:, b] = spikes[:, b*bin_size:(b+1)*bin_size].sum(axis=1)
    mid_bins = binned[:, nbins // 3 : 2 * nbins // 3]   # middle third of the trial
    return skew(mid_bins, axis=0).mean()


def fano_late_max_slope(spikes, bin_size=50, height_thresh=2.5):
    """Criterion 4: as criterion 2, but 0 if the peak is tall and in the first T/6.

    This catches high-sigma ramps, which have a sharp slope but peak much earlier
    than the range of step parameters allows.
    """
    ff, t = fano(spikes, bin_size)
    valid = ~np.isnan(ff)
    ff_v, t_v = ff[valid], t[valid]
    T_max = spikes.shape[1]

    peak_h = ff_v.max()
    peak_t = t_v[np.argmax(ff_v)]

    # veto: early & tall peak -> high-sigma ramp -> force low score
    if peak_t < T_max / 6 and peak_h > height_thresh:
        return 0.0

    return np.max(np.abs(np.diff(ff_v)))


def increment_skewness(spikes, bin_size=50):
    """Criterion 5: skewness of bin-to-bin changes in spike count, pooled over trials.

    A step trial has mostly small symmetric changes (Poisson noise) and one large
    positive change at the jump. Pooled across trials, these form a heavy right
    tail, so the skewness is positive. A ramp trial climbs gradually and has no
    such outliers, so the skewness is near zero. The jump can be anywhere in the
    trial, because every bin transition is pooled.
    """
    Ntrials, T = spikes.shape
    nbins = T // bin_size
    binned = spikes[:, :nbins*bin_size].reshape(Ntrials, nbins, bin_size).sum(axis=2)
    incr = np.diff(binned, axis=1).ravel()
    return skew(incr)
