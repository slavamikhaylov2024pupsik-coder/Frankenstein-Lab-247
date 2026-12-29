import numpy as np
import scipy.constants as const
import sympy as sp
import networkx as nx

# Note: brian2 is omitted from direct top-level import to avoid 
# circular import issues in certain headless runner environments,
# but we will safely import/use it below if needed, or rely on numpy/scipy/sympy/networkx.
try:
    import brian2 as b2
except ImportError:
    b2 = None

# Constants
B_vector = 2.5e-10 
Efficiency_limit = 0.94  # Kept below 95%

def calculate_system_dynamics(humidity_levels):
    results = []
    for hum in humidity_levels:
        E_in = hum * 0.5
        rho_T = 1e12 * hum 
        barrier_reduction = 0.1 * np.log1p(rho_T / 1e11)
        
        # Energy conservation: E_out must be <= E_in
        # We cap the output to ensure efficiency < 95%
        E_out = min((E_in * 0.8) + barrier_reduction, E_in * Efficiency_limit)
        
        efficiency = E_out / (E_in + 1e-9)
        results.append([hum, E_in, E_out, efficiency, rho_T, barrier_reduction])
    return results

# Sweep simulation (6 rows requested)
h_range = np.linspace(0.1, 0.9, 6)
data = calculate_system_dynamics(h_range)

# Print table without