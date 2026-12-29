"""Simulators for two models of single-trial spiking: a sudden step and a gradual ramp in firing rate.

A trial lasts one second and is divided into T time steps of dt = 1/T seconds. Rates are in Hz.
All random numbers come from numpy's global generator, so `numpy.random.seed` makes runs repeatable.
"""

import numpy as np


def gamma_isi_point_process(mean_counts, shape):
    """Draw the spike counts of one trial with gamma-distributed intervals between spikes.

    Time is rescaled so that one spike is expected per unit. In rescaled time the intervals are
    independent Gamma(shape, scale=1/shape) variables, which have mean 1. Shape 1 gives a Poisson
    process, and larger shapes give more regular spiking.

    mean_counts: (T,) expected number of spikes in each time step.
    Returns (T,) integer spike counts.
    """
    bin_ends = np.cumsum(mean_counts)
    duration = bin_ends[-1]
    if duration == 0:
        return np.zeros(len(bin_ends), dtype=int)
    n_intervals = 2 + int(2 * duration)
    while True:
        spike_times = np.cumsum(np.random.gamma(shape, 1 / shape, n_intervals))
        if spike_times[-1] >= duration:
            break
    spikes_so_far = np.searchsorted(spike_times, bin_ends, side="right")
    return np.diff(spikes_so_far, prepend=0)


class _SpikingModel:
    """Spike generation shared by both models.

    A subclass defines `_trials(Ntrials, T)`, which yields each trial's latent variable and its (T,)
    firing rate in Hz. A trial's spikes are drawn before the next trial is requested.
    """

    def __init__(self, isi_gamma_shape):
        self.isi_gamma_shape = isi_gamma_shape

    def _draw_spikes(self, mean_counts):
        if self.isi_gamma_shape is None:
            return np.random.poisson(mean_counts)
        return gamma_isi_point_process(mean_counts, self.isi_gamma_shape)

    def simulate(self, Ntrials=1, T=100, get_rate=True):
        """Simulate Ntrials independent trials of T time steps.

        Returns (spikes, latents, rates), or (spikes, latents) if get_rate is False.
        spikes: (Ntrials, T) integer spike counts.
        latents: the jump times (Ntrials,) of the step model, or the paths x (Ntrials, T) of the ramp.
        rates: (Ntrials, T) firing rates in Hz.
        """
        dt = 1 / T
        spikes, latents, rates = [], [], []
        for latent, rate in self._trials(Ntrials, T):
            latents.append(latent)
            rates.append(rate)
            spikes.append(self._draw_spikes(rate * dt))
        if get_rate:
            return np.array(spikes), np.array(latents), np.array(rates)
        return np.array(spikes), np.array(latents)


class StepModel(_SpikingModel):
    """The firing rate jumps from x0*Rh to Rh at a random time (Latimer et al., Science 2015).

    The jump time, in time steps, is negative binomial and may fall after the end of the trial.

    m: mean jump time, in time steps.
    r: shape of the jump-time distribution; a larger r gives less variable jump times.
    x0: rate before the jump, as a fraction of Rh.
    Rh: rate after the jump, in Hz.
    isi_gamma_shape: shape of the gamma intervals between spikes, or None for Poisson spiking.
    """

    def __init__(self, m=50, r=10, x0=0.2, Rh=50, isi_gamma_shape=None):
        super().__init__(isi_gamma_shape)
        self.m = m
        self.r = r
        self.x0 = x0
        self.Rh = Rh

    def _trials(self, Ntrials, T):
        steps = np.arange(T)
        for _ in range(Ntrials):
            jump_time = np.random.negative_binomial(self.r, self.r / (self.r + self.m))
            yield jump_time, np.where(steps < jump_time, self.x0 * self.Rh, self.Rh)


class RampModel(_SpikingModel):
    """The firing rate follows a noisy ramp x that stops for good on reaching 1.

    The rate is Rh*max(0, x), where x is Brownian motion with drift.

    beta: drift of x, per second.
    sigma: standard deviation of the change in x over one second.
    x0: starting value of x.
    Rh: rate at x = 1, in Hz.
    isi_gamma_shape: shape of the gamma intervals between spikes, or None for Poisson spiking.
    """

    def __init__(self, beta=0.5, sigma=0.2, x0=0.2, Rh=50, isi_gamma_shape=None):
        super().__init__(isi_gamma_shape)
        self.beta = beta
        self.sigma = sigma
        self.x0 = x0
        self.Rh = Rh

    def _trials(self, Ntrials, T):
        dt = 1 / T
        drift = self.beta * dt * np.arange(T)
        noise = self.sigma * np.sqrt(dt) * np.cumsum(np.random.standard_normal((Ntrials, T)), axis=1)
        x = self.x0 + drift + noise
        x[np.logical_or.accumulate(x >= 1, axis=1)] = 1
        for path in x:
            yield path, self.Rh * np.maximum(0, path)
