install.packages("remotes")
remotes::install_github("stan-dev/cmdstanr")
install_cmdstan()

library(cmdstanr)
library(mvtnorm)
mod <- cmdstan_model("/Users/jimeng/Documents/Movie Project/DLM/modelstring.stan",cpp_options = list(stan_threads = TRUE))
# cpp_options = list(stan_threads = TRUE))

##################################
## 2. Generating Simulated data ##
##################################

# Set random seed for reproducibility
set.seed(12345)

# Settings
N <- 100 # Number of panels
T <- 50 # Time points
K <- 3 # State dimension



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

V <- matrix(c(1, 0.5, 0.3, 0.5, 1, 0.2, 0.3, 0.2, 1), 3) # Example covariance matrix
nu <- 5 # Degrees of freedom for t-distribution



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


fit <- mod$sample(seed = 13,
                  data = stan_data, chains = 2, parallel_chains = 2, adapt_delta = 0.9, opencl_ids=c(0,0),
                  iter_warmup = 600,  iter_sampling = 300, max_treedepth = 10, threads_per_chain = 2)