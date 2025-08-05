# TVP-SSM: Time-Varying Parameter State-Space Model 
![R](https://img.shields.io/badge/R-276DC3?logo=r&logoColor=white)
![Stan](https://img.shields.io/badge/Stan-276DC3?logo=stan&logoColor=white)
![Bayesian](https://img.shields.io/badge/Bayesian-8A2BE2)

Bayesian state-space model with time-varying coefficients for panel data, implemented in Stan.

## Features
- ✅ Multi-equation state-space modeling
- 📈 Time-varying parameter estimation
- 🧮 Panel data support (N units × T time points)
- 🛡️ Robust t-distribution errors
- ⚡ Parallel MCMC sampling

## Installation
install.packages(c("rstan", "MASS", "mvtnorm", "MCMCpack"))

1. Run with simulated data:
  source("TVP_SSM.R")  # Simulates data and fits model

2. For your own data:
  stan_data <- list(
  T = n_timepoints,
  N = n_panels,
  K = state_dim,
  Y = your_dependent_vars,
  F1 = your_F_matrix, 
  X1 = your_covariates,
  ...
)
fit <- sampling(stanmodel, data = stan_data)

Output Examples:
# Posterior summaries
print(summary(fit, pars = c("alpha1", "beta1", "s1"))$summary)

# State trajectory visualization
s1_mean <- matrix(summary(fit, pars = "s1")$summary[,1], nrow = T)
matplot(s1_mean, type = "l", main = "Time-Varying Coefficients")
