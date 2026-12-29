"""Exact inference in hidden Markov models with K states and T time steps.

Shapes used throughout:
pi0: (K,) probabilities of the initial state.
transitions: (K, K) matrix whose rows are indexed by the current state, or (T-1, K, K) with one
    matrix for each step of a time-varying chain.
ll: (T, K) log-likelihood of each observation under each state.

The recursions are the scaled forward-backward algorithm (Rabiner 1989, section V.A). They work with
probabilities, which are rescaled at every step so that the whole vector does not underflow. A state
whose probability is below about 1e-308 of the total at some step can still be rounded to zero there.
"""

import numpy as np
from numba import njit
from scipy.special import gammaln

ZERO_MEAN_REPLACEMENT = 1e-8  # expected count that makes a spike very unlikely, but not impossible


def poisson_logpdf(counts, means):
    """Log Poisson probability of spike counts under each of K expected counts.

    counts: (T,) or (N, T) integers. means: (K,) expected counts per time step.
    Returns (T, K) or (N, T, K). A mean of exactly 0 is treated as 1e-8.
    """
    counts = np.asarray(counts)[..., None]
    means = np.where(np.equal(means, 0), ZERO_MEAN_REPLACEMENT, means)
    return counts * np.log(means) - means - gammaln(counts + 1)


# "contract" allows fused multiply-adds. They are faster, and avoid the very slow arithmetic on products
# too small for normal floating-point numbers, which are common when transitions are Gaussian.
@njit(cache=True, fastmath={"contract"})
def _predict(filtered, transition, predicted):
    """Write the distribution of the next state, (K,), into `predicted`.

    Rows of `transition` are added four at a time, which saves loads and stores of `predicted`.
    """
    K = len(filtered)
    in_fours = K - K % 4
    predicted[:] = 0
    for i in range(0, in_fours, 4):
        w0, w1, w2, w3 = filtered[i], filtered[i + 1], filtered[i + 2], filtered[i + 3]
        if w0 + w1 + w2 + w3 > 0:
            row0, row1, row2, row3 = transition[i], transition[i + 1], transition[i + 2], transition[i + 3]
            for j in range(K):
                predicted[j] = predicted[j] + w0 * row0[j] + w1 * row1[j] + w2 * row2[j] + w3 * row3[j]
    for i in range(in_fours, K):
        for j in range(K):
            predicted[j] += filtered[i] * transition[i, j]


@njit(cache=True)
def _update(belief, ll_t, likelihood):
    """Condition the state distribution `belief`, (K,), on one observation, in place.

    Writes the likelihood of each state, relative to the likeliest possible state, into `likelihood`.
    States of probability zero are left out, so that they cannot make the others underflow.
    Returns the log-probability of the observation given the earlier ones.
    """
    peak = -np.inf
    for k in range(len(belief)):
        if belief[k] > 0 and ll_t[k] > peak:
            peak = ll_t[k]
    if peak == -np.inf:
        return peak

    total = 0.0
    for k in range(len(belief)):
        likelihood[k] = np.exp(ll_t[k] - peak) if belief[k] > 0 else 0.0
        belief[k] *= likelihood[k]
        total += belief[k]
    belief /= total
    return peak + np.log(total)


@njit(cache=True)
def _log_evidence(pi0, transitions, ll):
    """Forward recursion that keeps only the current step. `transitions` is 3-D."""
    T, K = ll.shape
    belief, previous, likelihood = pi0.copy(), np.empty(K), np.empty(K)
    log_evidence = _update(belief, ll[0], likelihood)
    for t in range(1, T):
        if log_evidence == -np.inf:
            break
        belief, previous = previous, belief
        _predict(previous, transitions[min(t, len(transitions)) - 1], belief)
        log_evidence += _update(belief, ll[t], likelihood)
    return log_evidence


@njit(cache=True)
def _forward(pi0, transitions, ll):
    """Forward recursion that keeps every step. `transitions` is 3-D.

    Returns the filtered state probabilities (T, K), the relative likelihoods (T, K) and the
    log-probability of the observations.
    """
    filtered, likelihood = np.empty(ll.shape), np.empty(ll.shape)
    filtered[0] = pi0
    log_evidence = _update(filtered[0], ll[0], likelihood[0])
    for t in range(1, len(ll)):
        if log_evidence == -np.inf:
            break
        _predict(filtered[t - 1], transitions[min(t, len(transitions)) - 1], filtered[t])
        log_evidence += _update(filtered[t], ll[t], likelihood[t])
    return filtered, likelihood, log_evidence


# "reassoc" and "nsz" allow the sum over j to be vectorised.
@njit(cache=True, fastmath={"contract", "reassoc", "nsz"})
def _smooth(filtered, transitions, likelihood):
    """Backward recursion: turn the filtered probabilities, (T, K), into posteriors, in place.

    `future` is the probability of all later observations given each state, up to a constant factor.
    """
    T, K = filtered.shape
    future, weighted = np.ones(K), np.empty(K)
    for t in range(T - 2, -1, -1):
        transition = transitions[min(t + 1, len(transitions)) - 1]
        weighted[:] = likelihood[t + 1] * future
        for i in range(K):
            total = 0.0
            if filtered[t, i] > 0:
                for j in range(K):
                    total += transition[i, j] * weighted[j]
            future[i] = total
        future /= future.max()
        filtered[t] *= future
        filtered[t] /= filtered[t].sum()


def _as_arrays(pi0, transitions, ll):
    """Convert the inputs to contiguous float arrays, with `transitions` made 3-D, and check shapes.

    A constant transition matrix becomes a sequence of length 1, whose last entry is reused.
    """
    pi0, transitions, ll = (np.ascontiguousarray(a, dtype=np.float64) for a in (pi0, transitions, ll))
    T, K = ll.shape
    if pi0.shape != (K,) or transitions.shape not in ((K, K), (T - 1, K, K)):
        raise ValueError(f"shapes do not match: {pi0.shape}, {transitions.shape}, {ll.shape}")
    if transitions.ndim == 2:
        transitions = transitions[None]
    return pi0, transitions, ll


def hmm_normalizer(pi0, transitions, ll):
    """Log-probability of the observations, a float; -inf if they are impossible."""
    return _log_evidence(*_as_arrays(pi0, transitions, ll))


def hmm_expected_states(pi0, transitions, ll, filter=False):
    """Probability of each state at each time step, and the log-probability of the observations.

    Returns (posterior, log_evidence). posterior is (T, K), and its row t is conditioned on all the
    observations or, if filter is True, on those up to and including t. If the observations are
    impossible, the posterior is undefined and filled with NaN, and log_evidence is -inf.
    """
    pi0, transitions, ll = _as_arrays(pi0, transitions, ll)
    posterior, likelihood, log_evidence = _forward(pi0, transitions, ll)
    if log_evidence == -np.inf:
        posterior[:] = np.nan
    elif not filter:
        _smooth(posterior, transitions, likelihood)
    return posterior, log_evidence
