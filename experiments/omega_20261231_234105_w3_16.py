import numpy as np
import scipy.constants as const
import networkx as nx
from brian2 import *

# Physical Constants
E_IN_BASELINE = 1e-3
EFFICIENCY_LIMIT = 0.94  # Kept strictly < 0.95

def calculate_energy_dynamics(flux, dispersion):
    """
    Calculates output energy ensuring E_out <= E_in * efficiency.
    Entropy loss is modeled as a function of dispersion.
    """
    entropy_loss = 1.0 / (1.0 + dispersion)
    e_out = flux * EFFICIENCY_LIMIT * entropy_