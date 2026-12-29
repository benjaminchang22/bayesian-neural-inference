"""Bayesian model selection between the ramp and step models.

Provides the dataset likelihoods under each hidden Markov model, the marginal
likelihoods and Bayes factor on a parameter grid, the priors, and the simulators
used to test model selection.
"""

import numpy as np
import numpy.random as npr
from scipy.special import logsumexp

from .hmm import (ramp_transition_matrix, ramp_initial_dist, simulate_ramp_hmm,
                  step_transition_matrix, simulate_step_hmm)
from .inference import hmm_normalizer, poisson_logpdf
from .models import gamma_isi_point_process


# Per-trial / per-dataset log-likelihoods under each discrete-state HMM

def ramp_loglik(spike_trains, beta, sigma, T, R_h, x0, K):
    """Sum over trials of log P(spikes | beta, sigma) under the ramp HMM (K states)."""
    dt = 1.0 / T
    A   = ramp_transition_matrix(beta, sigma, K, T)
    pi0 = ramp_initial_dist(x0, sigma, K, T)
    mean_count = R_h * np.linspace(0.0, 1.0, K) * dt

    total = 0.0
    for trial in spike_trains:
        obs_ll = poisson_logpdf(trial, mean_count)
        total += hmm_normalizer(pi0, A, obs_ll)
    return total


def step_loglik(spike_trains, m, r, T, R_h, x0):
    """Sum over trials of log P(spikes | m, r) under the (r+1)-state step HMM.

    Uses the pi0 @ A**r initial distribution to compensate the r-step delay of
    the (r+1)-state chain (equivalent to prepending r observation-less rows).
    """
    r = int(r)
    dt = 1.0 / T
    p_jump = r / (r + m)
    A = step_transition_matrix(p_jump, r)

    pi0 = np.zeros(r + 1)
    pi0[0] = 1.0
    start_dist = pi0 @ np.linalg.matrix_power(A, r)

    mean_count = np.full(r + 1, x0 * R_h * dt)
    mean_count[r] = R_h * dt                                  # post-jump (upper) state

    total = 0.0
    for trial in spike_trains:
        obs_ll = poisson_logpdf(trial, mean_count)
        total += hmm_normalizer(start_dist, A, obs_ll)
    return total


# Marginal likelihoods (grid approximation) and the Bayes factor

def log_marginal_ramp(spikes, log_prior, beta_axis, logsig_axis, T, R_h, x0, K):
    """log P(spikes | ramp), marginalising over (beta, log sigma) on the grid.

    log_prior must be shaped (len(beta_axis), len(logsig_axis)) and have
    exp(log_prior) summing to 1 over the grid (so the dtheta volume element is
    already absorbed and the ramp/step Bayes factor is comparable).
    """
    ll = np.array([[ramp_loglik(spikes, b, np.exp(ls), T, R_h, x0, K)
                    for ls in logsig_axis] for b in beta_axis])
    return logsumexp(ll + log_prior)


def log_marginal_step(spikes, log_prior, m_axis, r_axis, T, R_h, x0):
    """log P(spikes | step), marginalising over (m, r) on the grid.

    log_prior must be shaped (len(m_axis), len(r_axis)) and normalised as above.
    """
    ll = np.array([[step_loglik(spikes, m, int(r), T, R_h, x0)
                    for r in r_axis] for m in m_axis])
    return logsumexp(ll + log_prior)


def log_bayes_factor(spikes, ramp_lp, step_lp, grids, T, R_h, x0, K):
    """log [ P(spikes|ramp) / P(spikes|step) ].  >0 favours ramp, <0 favours step."""
    beta_axis, logsig_axis, m_axis, r_axis = grids
    lm_ramp = log_marginal_ramp(spikes, ramp_lp, beta_axis, logsig_axis, T, R_h, x0, K)
    lm_step = log_marginal_step(spikes, step_lp, m_axis, r_axis, T, R_h, x0)
    return lm_ramp - lm_step


def classify(spikes, true_model, ramp_lp, step_lp, grids, T, R_h, x0, K):
    """Return True if the Bayes factor selects the true model, else False."""
    bf = log_bayes_factor(spikes, ramp_lp, step_lp, grids, T, R_h, x0, K)
    return (bf > 0) if true_model == 'ramp' else (bf < 0)


# Priors on the parameter grid

def uniform_log_prior(shape):
    """Uniform log-prior over a grid of the given shape (exp sums to 1)."""
    n = int(np.prod(shape))
    return np.full(shape, -np.log(n))


def _truncgauss_logp(axis, center, sd):
    """1-D truncated-Gaussian log-prior evaluated on `axis`, normalised to sum to 1."""
    lp = -0.5 * ((axis - center) / sd) ** 2
    return lp - logsumexp(lp)


def build_truncgauss_priors(frac, beta_axis, logsig_axis, m_axis, r_axis, centers=None):
    """Independent truncated-Gaussian priors for both models.

    SD of each parameter = frac * (length of its grid range). Default centres are
    the grid midpoints; pass `centers={'beta':..,'logsig':..,'m':..,'r':..}` to
    shift them.

    x0 is not included: it is treated as known, so the priors are only over the
    inferred parameters. Returns (ramp_lp, step_lp) shaped
    (len(beta_axis), len(logsig_axis)) and (len(m_axis), len(r_axis)).
    """
    mid = lambda a: 0.5 * (a[0] + a[-1])
    rng = lambda a: a[-1] - a[0]
    c = centers or {}

    lp_b = _truncgauss_logp(beta_axis,   c.get('beta',   mid(beta_axis)),   frac * rng(beta_axis))
    lp_s = _truncgauss_logp(logsig_axis, c.get('logsig', mid(logsig_axis)), frac * rng(logsig_axis))
    lp_m = _truncgauss_logp(m_axis,      c.get('m',      mid(m_axis)),      frac * rng(m_axis))
    lp_r = _truncgauss_logp(r_axis,      c.get('r',      mid(r_axis)),      frac * rng(r_axis))

    ramp_lp = lp_b[:, None] + lp_s[None, :]      # product of two normalised 1-D priors -> sums to 1
    step_lp = lp_m[:, None] + lp_r[None, :]
    return ramp_lp, step_lp


# Spike emission (Poisson when shape = 1)

def emit_gamma(rates, shape, dt):
    """Emit spikes via the gamma-ISI process, one trial (row) at a time.

    `rates` is (Ntrials, T) firing rates in Hz; gamma_isi_point_process expects a
    *mean-count* vector (rate*dt) per single trial, so we apply it row-by-row.
    shape == 1 recovers Poisson.
    """
    return np.array([gamma_isi_point_process(rate * dt, shape) for rate in rates]).astype(int)


# True-parameter samplers and dataset generation

def sample_ramp_uniform(beta_range=(0.0, 4.0), logsig_range=(np.log(0.04), np.log(4.0))):
    beta  = npr.uniform(*beta_range)
    sigma = np.exp(npr.uniform(*logsig_range))
    return beta, sigma


def sample_step_uniform(m_range=(0.0, 75.0), r_choices=(1, 2, 3, 4, 5, 6)):
    return npr.uniform(*m_range), int(npr.choice(r_choices))


def is_ramp_like(rates, R_h, T, rise_frac=0.2, span_frac=0.4):
    """Keep datasets whose trial-averaged PSTH climbs gradually (classic LIP ramp).

    Applied to both models: for the step model this selects jump-time
    distributions broad enough that the averaged PSTH mimics a ramp (the hard,
    interesting regime).
    """
    psth = rates.mean(axis=0)
    lo, hi = psth[0], psth[-1]
    rise = hi - lo
    if rise < rise_frac * R_h:                       # must actually climb
        return False
    t20 = np.argmax(psth >= lo + 0.2 * rise)
    t80 = np.argmax(psth >= lo + 0.8 * rise)
    return (t80 - t20) >= span_frac * T              # 20->80% rise spans >= span_frac of trial


def _step_rates(m, r, N, T, R_h, x0):
    """Simulate the (r+1)-state step HMM and map states to a (N, T) rate array."""
    r = int(r)
    _, post = simulate_step_hmm(m, r, T + r, N)       # simulate T+r, trim the r-step delay
    return np.where(post[:, r:] == 1, R_h, x0 * R_h)


def make_ramplike_dataset(true_model, N, shape, T, R_h, x0, K):
    """Sample params uniformly, reject until the PSTH is ramp-like, then emit spikes."""
    while True:
        if true_model == 'ramp':
            beta, sigma = sample_ramp_uniform()
            _, xs = simulate_ramp_hmm(beta, sigma, x0, K, T, N)
            rates = R_h * xs
        else:
            m, r = sample_step_uniform()
            rates = _step_rates(m, r, N, T, R_h, x0)
        if is_ramp_like(rates, R_h, T):
            return emit_gamma(rates, shape, 1.0 / T)


def simulate_ramp(beta, sigma, N, shape, T, R_h, x0, K):
    """Fixed-parameter ramp dataset."""
    _, xs = simulate_ramp_hmm(beta, sigma, x0, K, T, N)
    return emit_gamma(R_h * xs, shape, 1.0 / T)


def simulate_step(m, r, N, shape, T, R_h, x0):
    """Fixed-parameter step dataset."""
    rates = _step_rates(m, r, N, T, R_h, x0)
    return emit_gamma(rates, shape, 1.0 / T)
