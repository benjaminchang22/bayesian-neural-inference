"""Discrete-state hidden Markov models of the ramp and step models."""

import numpy as np
from scipy.stats import norm
from scipy.special import logsumexp


def ramp_transition_matrix(beta, sigma, K, T):
    """A[i,j] = P(x_{t+1} = state j | x_t = state i). Rows sum to 1."""
    dt = 1 / T
    x_grid = np.linspace(0, 1, K)              # the K discrete x values
    sigma_step = sigma * np.sqrt(dt)

    logA = np.zeros((K, K))
    for i in range(K):
        mu = x_grid[i] + beta * dt
        log_row = norm.logpdf(x_grid, loc=mu, scale=sigma_step)   # stable: no underflow
        logA[i] = log_row - logsumexp(log_row)                    # normalise in log-space
    A = np.exp(logA)

    A[K - 1] = 0.0                             # x = 1 is absorbing
    A[K - 1, K - 1] = 1.0
    return A


def ramp_initial_dist(x0, sigma, K, T):
    """pi0[k] = P(x_0 = state k); discretises x_0 = x0 + sigma*sqrt(dt)*N(0,1)."""
    x_grid = np.linspace(0, 1, K)
    sigma0 = sigma * np.sqrt(1 / T)
    # prob. approx. = PDF height * dx, normalising cancels out the dx
    log_pi0 = norm.logpdf(x_grid, loc=x0, scale=sigma0)
    log_pi0 -= logsumexp(log_pi0)
    return np.exp(log_pi0)


def simulate_ramp_hmm(beta, sigma, x0, K, T, Ntrials):
    """Simulate Ntrials trajectories of the discrete-state ramp HMM.
    Returns the state-index trajectories and the corresponding x_t values.
    """
    A   = ramp_transition_matrix(beta, sigma, K, T)
    pi0 = ramp_initial_dist(x0, sigma, K, T)

    states = np.zeros((Ntrials, T), dtype=int)
    for tr in range(Ntrials):
        states[tr, 0] = np.random.choice(K, p=pi0)        # draw initial state
        for t in range(1, T):
            curr = states[tr, t - 1]        # current state index
            states[tr, t] = np.random.choice(K, p=A[curr])        # next state drawn from row of A

    xs = states / (K - 1)        # state index k -> x value
    return states, xs


def step_transition_matrix(p, r):
    """(r+1)-state step HMM: states 0..r-1 = pre-step, state r = post-step."""
    A = np.zeros((r + 1, r + 1))
    for i in range(r):
        A[i, i]     = 1 - p
        A[i, i + 1] = p
    A[r, r] = 1.0                              # absorbing post-step state
    return A


def simulate_step_hmm(m, r, T, Ntrials):
    """Simulate Ntrials trajectories of the (r+1)-state step HMM.
    Returns the state-index trajectories and the binary step state u_t."""
    p   = r / (r + m)
    A   = step_transition_matrix(p, r)
    pi0 = np.zeros(r + 1); pi0[0] = 1.0        # start in state 0

    states = np.zeros((Ntrials, T), dtype=int)
    for tr in range(Ntrials):
        states[tr, 0] = np.random.choice(r + 1, p=pi0)        # draw initial state
        for t in range(1, T):
            curr = states[tr, t - 1]        # current state index
            states[tr, t] = np.random.choice(r + 1, p=A[curr])        # next state drawn from row of A

    u = (states == r).astype(int)              # 0 = pre-step, 1 = post-step
    return states, u


def jump_times(states, jump_state):
    """First time step each trial reaches `jump_state` (= T if it never does)."""
    jt = []
    for row in states:
        idx = np.where(row == jump_state)[0]
        jt.append(idx[0] if len(idx) > 0 else len(row))
    return np.array(jt)
