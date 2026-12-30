import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx
from brian2 import *

# --- 1. Brian2 Spiking Neural Architecture for Co-Adaptive Neuro-Interface (D3) ---
default_clock.dt = 0.1 * ms
tau_m = 10 * ms