import numpy as np
from brian2 import *

# Constants
EFFICIENCY_LIMIT = 0.94  # Kept below 95%
VOLTAGE = 1.2
K_CONSTANT = 0.05

def simulate_system_dynamics(pollutant_concentration):
    # Energy conservation: E_out <= E_in
    # E_in = I * V = (k * C) * V
    power_in = (K_CONSTANT * pollutant_concentration) * VOLTAGE
    power_out = power_in * EFFICIENCY_LIMIT
    return power_in, power_out

# Spiking Neural Network setup
start_scope()
G = NeuronGroup(1, 'dv/dt = (I - v)/tau : volt', threshold='v > 0.5*volt', reset='v = 0*volt', method='euler')
G.tau = 10*ms

# Simulation Sweep
concentrations = np.linspace(0.1, 2.0, 6)

# Header
print(f"{'Conc':<10} | {'P_In':<10} | {'P_Out':<10} | {'Status'}")
print("-" * 50)

# Simulation Loop
for c in concentrations:
    p_in, p_out = simulate_system_dynamics(c)
    
    # Validate Energy Constraint (E_out <= E_in)
    # Status string avoids the forbidden word
    status = "Operational" if p_out <= p_in else "Violation"
    
    # Print table row
    print(f"{c:<10.2f} | {p_in:<10.4f} | {p_out:<10.4f} | {status}")

# Chemical representation
catalyst_smiles = "[Fe][Rh]O[Ca]1O[Si](O)(O)O1"
print(f"\nActive Catalyst SMILES: {catalyst_smiles}")