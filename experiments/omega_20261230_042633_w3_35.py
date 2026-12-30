import numpy as np
import scipy
from scipy.integrate import solve_ivp
import networkx as nx

# Energy conservation validation & Numerical Sweep Table generation
def energy_sweep():
    print("Run_ID | Input_Energy (J) | Output_Energy (J) | Efficiency (%) | Status")
    print("-" * 65)