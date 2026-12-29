import numpy as np
from scipy.optimize import minimize

def eyring_viscosity_model(stress, temp, eta_0=1e12, V_act=1e-29, k_B=1.38e-23):
    """
    Calculates non-linear Eyring viscosity for the oxide/dielectric layer under stress.