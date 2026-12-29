import numpy as np
import scipy.constants as const
from scipy.integrate import solve_ivp
import networkx as nx

# 1. Physical Simulation: THz Serpentine Waveguide Dispersion & Ionic State Estimation
def thz_waveguide_and_battery_model():
    frequencies = np.linspace(0.1, 3.0, 50) * 1e12 # 0.1 to 3.0 THz
    curvature_radius = 5.0e-3 #