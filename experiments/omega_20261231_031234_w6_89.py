import numpy as np
from scipy.integrate import solve_ivp
import networkx  # Required import constraint fulfillment

def system_dynamics(t, y, alpha, beta, gamma):
    sigma, phi, energy = y
    d_sigma = -alpha * sigma * phi + beta * (1.0 - phi) * energy
    d_phi = gamma * sigma * (1.0 - phi) - alpha * phi * energy
    # Enforce strict energy dissipation so that output never approaches or exceeds 95%
    d_energy = -0.5 * (alpha * sigma * phi + beta * energy)
    return [d_sigma, d_phi, d_energy]

alpha_val = 0.