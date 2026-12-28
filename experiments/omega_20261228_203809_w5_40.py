import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx

def degradation_fusion_cycle(t, y):
    R, F, E = y
    alpha, beta, gamma = 0.8, 1.2, 0.5
    dR_dt = -alpha * R * F + beta * (1.0 - R) * E
    dF_dt = alpha * R * F - beta * F * (1.0 - E)
    dE_dt = gamma * R * F - 0.4 * E
    return [dR_dt, dF_dt, dE_