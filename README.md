# Bayesian neural inference

Can spike trains alone show whether a neuron's firing rate climbs gradually or jumps in a single step? This project answers the question on simulated data with hidden Markov models and Bayesian model selection, then tests when the answer can be trusted.

Neurons in the lateral intraparietal area (LIP) of the brain become more active, on average, as an animal makes a decision. There are two competing explanations:

- **Ramp:** each neuron's firing rate climbs gradually, which suggests that LIP accumulates the evidence for the decision.
- **Step:** the firing rate jumps once, at a random time, which suggests that LIP reflects a decision made elsewhere.

Averaged over trials, random steps look just like a ramp, so the average rate cannot settle the question ([Latimer et al., 2015](https://doi.org/10.1126/science.aaa4056)).

![Simulated ramp and step models](figures/01_model_behaviour.png)

*Ramp model (top): latent variable in 50 trials for two parameter settings, and the time at which it reaches its bound. Step model (bottom): spikes in 50 trials, with jump times in red, and the jump-time distribution.*

## Method

Both models have a hidden state that sets the firing rate $r_t$. The observed spike count in each time bin is Poisson, $n_t \sim \text{Poisson}(r_t\,dt)$.

| | Ramp | Step |
|---|---|---|
| Hidden state | $x_{t+1} = x_t + \beta\,dt + \sigma\sqrt{dt}\,\epsilon_t$, held at 1 once it gets there | Low, then high after a jump at time $\tau$ |
| Firing rate | $R_h \max(0, x_t)$ | $x_0 R_h$ before the jump, $R_h$ after |
| Free parameters | Drift $\beta$, noise $\sigma$ | Mean $m$ and shape $r$ of the negative binomial jump time |

1. **Hidden Markov models.** The ramp's latent variable is placed on a grid of up to 100 states. The step model is represented exactly by $r + 1$ states, which count the successes behind the negative binomial jump time.
2. **Latent-state inference.** The forward-backward algorithm gives the posterior over the hidden state in each trial.
3. **Parameter inference.** The forward pass gives the likelihood of each trial. Evaluating it on a parameter grid gives the posterior over the parameters.
4. **Model selection.** Summing the likelihood over the grid, weighted by the prior, gives each model's marginal likelihood. The model with the larger one is chosen, which is the sign of the log Bayes factor.
5. **Stress tests.** The selection is repeated with a wrong prior, and with spikes that are more regular than Poisson.

## Results

### The hidden state can be recovered from spikes

![Inferred latent state for both models](figures/05_latent_state_inference.png)

*Left: the inferred state against the truth. Right: using the whole trial (smoothing) against using only past spikes (filtering).*

Inference is most accurate for a ramp with strong drift and low noise, and for a step with an early jump and a large change in rate. The error grows when only past spikes are used.

### Bayesian model selection far outperforms summary statistics

A classifier built from three summary statistics of the spike trains reaches 76.5% accuracy with 300 trials per dataset and hand-picked thresholds. With thresholds fitted on separate training data, it reaches 79.5%. With 25 trials or fewer it calls almost every ramp a step. Bayesian selection made no errors in 30 datasets per model from 25 trials upwards.

![Error rates of Bayesian selection and summary statistics](figures/07_bayesian_vs_summary_statistics.png)

*Misclassification rate against the number of trials $N$. The prior matches the distribution of the true parameters.*

The posterior also gives honest error bars. The absolute error of the parameter estimates is, on average, 0.7 to 1.0 times the posterior standard deviation.

### More data corrects a wrong prior, but not a wrong likelihood

![Error rates under model mismatch](figures/08_model_mismatch.png)

*(a) Error rates as spiking becomes more regular than Poisson (shape 1). (b) Wrong prior. (c) Wrong spiking model.*

| Mismatch | Error with few trials ($N = 10$) | Error with many trials ($N = 400$) |
|---|---|---|
| Wrong prior | Ramp 60%, step 17% | Ramp 0%, step 0% |
| Wrong spiking model | Ramp 57%, step 30% | Ramp 0%, **step 100%** |

A wrong prior is a single fixed term, so the data outweigh it. A wrong spiking model biases every trial in the same direction, so more data makes the wrong answer more certain.

In this setting regular spiking favours the ramp, because the ramp can lower its noise $\sigma$ to match regular spikes and the step model has no equivalent. In a small check with a larger change in rate (5-fold instead of 2-fold), the true steps were classified correctly again. The bias therefore depends on the experiment as well as the neuron. [Chandrasekaran et al. (2018)](https://doi.org/10.1101/430710) found the opposite bias, towards the step, in their simulations of regular spiking.

### Limitations

- All data are simulated. The error rates need not carry over to real recordings.
- The starting level $x_0$ and maximum rate $R_h$ are treated as known.
- Most error rates come from 30 datasets per model, so each has a standard error of up to 9 percentage points. Panel (a) above uses 100.
- The hand-picked thresholds of the summary-statistic classifier were chosen by looking at histograms like those of its test data, so its 76.5% may be slightly optimistic. The fitted thresholds avoid this.

## Running the code

Python 3.12 or later is needed. The notebooks were checked with Python 3.13 and the package versions in `requirements.txt`.

```bash
git clone https://github.com/benjaminchang22/bayesian-neural-inference.git
cd bayesian-neural-inference
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab notebooks
```

The notebooks are saved with their outputs, so they can be read without being run. Each one runs on its own, from top to bottom. The largest parameter sweeps, in notebooks 06 to 08, take hours. By default these notebooks load the saved results in `results/`. Set `RUN_SWEEPS = True` near the top to repeat a sweep.

## Contents

| Notebook | Topic |
|---|---|
| [01](notebooks/01_model_behaviour.ipynb) | Behaviour of the two models: spike trains, average rate and Fano factor |
| [02](notebooks/02_summary_statistic_classifier.ipynb) | Classification with summary statistics |
| [03](notebooks/03_ramp_hmm.ipynb), [04](notebooks/04_step_hmm.ipynb) | Hidden Markov models of the ramp and the step |
| [05](notebooks/05_latent_state_inference.ipynb) | Inferring the hidden state |
| [06](notebooks/06_parameter_inference.ipynb) | Inferring the parameters, and checking the error bars |
| [07](notebooks/07_model_selection.ipynb) | Bayesian model selection with matched and mismatched priors |
| [08](notebooks/08_model_mismatch.ipynb) | Wrong prior against wrong spiking model |
| [09](notebooks/09_non_poisson_spiking.ipynb) | Why regular spiking favours the ramp |

| Module in `neural_inference/` | Contents |
|---|---|
| `models.py` | Ramp and step simulators |
| `inference.py` | Poisson log-likelihood and the forward-backward algorithm |
| `hmm.py` | Ramp and step models as hidden Markov models |
| `model_selection.py` | Likelihoods, priors, marginal likelihoods and Bayes factor |
| `spike_statistics.py` | Average rate, Fano factor and classification criteria |

## Reference

K. W. Latimer, J. L. Yates, M. L. R. Meister, A. C. Huk and J. W. Pillow, "Single-trial spike trains in parietal cortex reveal discrete steps during decision-making", *Science* 349, 184–187 (2015). This repository is an independent implementation of the ramp and step models compared in that paper.
