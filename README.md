
# Revisiting Differentially Private Hyper-parameter Tuning

This library provides privacy accounting methods for hyperparameter tuning in differentially private machine learning, particularly for scenarios involving truncated negative binomial distributions.

## Installation

Install the required dependencies:

```bash
cd audit_hyper
conda env create -f environment.yml
conda activate private_hyper_tuning
```

## Quick Start

### Basic Usage

Here's a simple example of how to use the library to compute privacy guarantees for differentially private hyperparameter tuning:

```python
import audit.hyperparam_privacy as hp
import audit.accounting as act

# Define hyperparameters
q_b = 1          # tau in the paper (sampling rate)
steps = 1000     # N in the paper (number of training steps)
eta = 1          # eta parameter for TNB distribution
gamma = 1e-3     # gamma parameter for TNB distribution

# Create truncated negative binomial distribution
K_distribution = hp.truncated_negative_binomial(
    k_infi = int(1e5),  # store the first 100000 elements
    eta = eta, 
    gamma = gamma
)

# Initialize hyperparameter privacy mechanism
hppm = hp.hyperparam_privacy_f_dp(
    q = q_b,
    steps = steps,
    k_distribution = K_distribution,
)

# Base algorithm privacy parameters
base_epsilon = 1    # epsilon_B in the paper
delta = 1e-5

# Create base algorithm privacy mechanism
sgm_privacy = act.sgm(  
    q = q_b,
    steps = steps,
)

# Compute noise standard deviation for base algorithm
std, _ = sgm_privacy.std_from_eps_delta(base_epsilon, delta)
print(f'Standard deviation: {std}')

# Compute final epsilon after hyperparameter tuning
epsilon_after_hyperparameter_tuning, _ = hppm.eps_from_std(std, delta)
print(f'Final epsilon after hyperparameter tuning: {epsilon_after_hyperparameter_tuning}')
```
