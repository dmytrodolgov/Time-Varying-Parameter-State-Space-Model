library(MASS)
library(rstan)
library(mvtnorm)
library(MCMCpack)

rstan_options(auto_write = TRUE)
options(mc.cores = parallel::detectCores())

#############################
# 1. Setup the Stan Model ##
#############################

modelstring ="
data {
  int<lower=0> T;        // Time points
  int<lower=0> N;        // Number of panels
  int<lower=0> K;        // State dimension (number of time varying parameters)
  matrix[3, T * N] Y;    // Observations (Dependent Variables)
  matrix[K, T * N] F1;   // F matrix for observation equation 1
  matrix[K, T * N] F2;   // F matrix for observation equation 2
  matrix[K, T * N] F3;   // F matrix for observation equation 3
  matrix[2, T * N] X1;   // Independent variables for observation equation 1
  matrix[2, T * N] X2;   // Independent variables for observation equation 2
  matrix[2, T * N] X3;   // Independent variables for observation equation 3
}

parameters {
  vector[N] alpha1;                       // Panel-specific intercepts for observation equation 1
  vector[N] alpha2;                       // Panel-specific intercepts for observation equation 2
  vector[N] alpha3;                       // Panel-specific intercepts for observation equation 3
  matrix[K, T] s1;                       // States (Time Varying Coefficients theta) for observation equation 1
  matrix[K, T] s2;                       // States (Time Varying Coefficients theta) for observation equation 2
  matrix[K, T] s3;                       // States (Time Varying Coefficients theta) for observation equation 3
  vector[2] beta1;                       // Non Time Varying Coefficients for X1
  vector[2] beta2;                       // Non Time Varying Coefficients for X2
  vector[2] beta3;                       // Non Time Varying Coefficients for X3
  cov_matrix[3] V;                       // Observation error covariance matrix
  real<lower=0> nu;                      // Degrees of freedom for t-distribution
  real<lower=0> sigma_s1;                // System noise for state 1
  real<lower=0> sigma_s2;                // System noise for state 2
  real<lower=0> sigma_s3;                // System noise for state 3
}

model {
  // Observation Equations - Likelihood
  for(n in 1:N) {
    for(t in 1:T) {
      int index = t + (n - 1) * T;
      vector[3] mu;
      mu[1] = alpha1[n] + dot_product(F1[:, index], s1[:, t]) + dot_product(beta1, X1[:, index]);
      mu[2] = alpha2[n] + dot_product(F2[:, index], s2[:, t]) + dot_product(beta2, X2[:, index]);
      mu[3] = alpha3[n] + dot_product(F3[:, index], s3[:, t]) + dot_product(beta3, X3[:, index]);
      Y[:, index] ~ multi_student_t(nu, mu, V);
    }
  }
  
  // State Equations - State transitions
  s1[:, 1] ~ normal(0, 1);  // Initial state priors
  s2[:, 1] ~ normal(0, 1);
  s3[:, 1] ~ normal(0, 1);
  for(t in 2:T) {
    s1[:, t] ~ normal(s1[:, t-1], sigma_s1);
    s2[:, t] ~ normal(s2[:, t-1], sigma_s2);
    s3[:, t] ~ normal(s3[:, t-1], sigma_s3);
  }

  // Priors for Model Parameters
  alpha1 ~ normal(0, 10);
  alpha2 ~ normal(0, 10);
  alpha3 ~ normal(0, 10);
  beta1 ~ normal(0, 2);
  beta2 ~ normal(0, 2);
  beta3 ~ normal(0, 2);
  nu ~ gamma(2, 0.1);
  V ~ inv_wishart(4, diag_matrix(rep_vector(1, 3)));
  sigma_s1 ~ normal(0, 1);
  sigma_s2 ~ normal(0, 1);
  sigma_s3 ~ normal(0, 1);
}
"
stanmodel <- stan_model(model_code = modelstring)

##################################
## 2. Generating Simulated data ##
##################################

# Set random seed for reproducibility
set.seed(12345)

# Settings
N <- 100       # Number of panels
T <- 50        # Time points
K <- 3         # State dimension

# Simulate state dynamics
state_transition <- function(prev_state, sigma) {
  rnorm(length(prev_state), prev_state, sigma)
}

# Initial states (Time Varying Coefficients)
s1_initial <- rnorm(K)
s2_initial <- rnorm(K)
s3_initial <- rnorm(K)

s1 <- matrix(0, K, T)
s2 <- matrix(0, K, T)
s3 <- matrix(0, K, T)

s1[, 1] <- s1_initial
s2[, 1] <- s2_initial
s3[, 1] <- s3_initial

for(t in 2:T) {
  s1[, t] <- state_transition(s1[, t-1], 1)
  s2[, t] <- state_transition(s2[, t-1], 1)
  s3[, t] <- state_transition(s3[, t-1], 1)
}

# Panel-specific intercepts
alpha1 <- rnorm(N, 0, 10)
alpha2 <- rnorm(N, 0, 10)
alpha3 <- rnorm(N, 0, 10)

# Non Time Varying Coefficients
beta1 <- c(2, -3)
beta2 <- c(1, 0.5)
beta3 <- c(-1, 2)

# Simulate data
Y <- matrix(0, 3, T * N)
F1 <- F2 <- F3 <- matrix(rnorm(K * T * N), K, T * N)
X1 <- matrix(rnorm(2 * T * N), 2, T * N)
X2 <- matrix(rnorm(2 * T * N), 2, T * N)
X3 <- matrix(rnorm(2 * T * N), 2, T * N)

V <- matrix(c(1, 0.5, 0.3, 0.5, 1, 0.2, 0.3, 0.2, 1), 3)  # Example covariance matrix
nu <- 5  # Degrees of freedom for t-distribution

for(n in 1:N) {
  for(t in 1:T) {
   index <- t + (n - 1) * T
   mu <- c(alpha1[n] + crossprod(F1[, index], s1[, t]) + crossprod(beta1, X1[, index]),
            alpha2[n] + crossprod(F2[, index], s2[, t]) + crossprod(beta2, X2[, index]),
            alpha3[n] + crossprod(F3[, index], s3[, t]) + crossprod(beta3, X3[, index]))
    
    Y[, index] <- rmvt(n = 1, delta = mu, sigma = V, df = nu)
  }
}

stan_data <- list(T = T, N = N, K = K, Y = Y, F1 = F1, F2 = F2, F3 = F3, X1 = X1, X2 = X2, X3 = X3)

######################
## 3. Fit the Model ##
######################

fit_stan <- sampling(
  stanmodel,
  data = stan_data,
  chain = 1,
  iter = 30,
  refresh = 5,
  control = list(max_treedepth = 15, adapt_delta = 0.995)
)

#####################
## 4. Post Fitting ##
#####################

fit_summary <- summary(fit_stan)
print(fit_summary$summary)

alpha1_summary <- summary(fit_stan, pars = c("alpha1"), probs = c(0.1, 0.9))$summary
s1_summary <- summary(fit_stan, pars = c("s1"), probs = c(0.1, 0.9))$summary
s2_summary <- summary(fit_stan, pars = c("s2"), probs = c(0.1, 0.9))$summary
s3_summary <- summary(fit_stan, pars = c("s3"), probs = c(0.1, 0.9))$summary

print(alpha1_summary)
print(s1_summary)
print(s2_summary)
print(s3_summary)

# Examine the results

s1_mean=matrix(s1_summary[,1], nrow=50,byrow=FALSE)
s2_mean=matrix(s2_summary[,1], nrow=50,byrow=FALSE)
s3_mean=matrix(s3_summary[,1], nrow=50,byrow=FALSE)
matplot(s1_mean)
matplot(s2_mean)
matplot(s3_mean)





