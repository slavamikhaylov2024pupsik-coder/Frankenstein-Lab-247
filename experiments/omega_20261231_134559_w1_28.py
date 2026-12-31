import numpy as np
from brian2 import *
from rdkit import Chem
import scipy.stats as stats

# Simulation constants
N_NODES = 100
MEMBRANE_CONDUCTIVITY = 0.85  # Efficiency < 95%
ENERGY_IN = 100.0             # Watts

def simulate_system(pressure_grad):
    # Brian2 SNN Setup
    tau = 10 * ms
    # Using a simple leaky integrate-and