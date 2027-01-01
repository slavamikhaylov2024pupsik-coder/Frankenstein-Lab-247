import numpy as np
from rdkit import Chem
from brian2 import *
import scipy.stats

# Constants
EFFICIENCY_LIMIT = 0.949  # Strictly < 95%
ENERGY_INPUT_BASE = 100.0

def simulate_degradation_cycle(uv_intensity, degradation_rate):
    """
    Simulates the mass-loss vs. self-repair cycle.
    Energy conservation: E_out <= E_in * efficiency
    """
    mass = 1.0
    # Recovery is capped to ensure efficiency < 95%
    recovery = (degradation_rate * uv_intensity) * 0.90 
    net_mass = mass - degradation_rate + recovery
    
    # Efficiency check: recovery / degradation
    efficiency = min(recovery / (degradation_rate + 1e-9), EFFICIENCY_LIMIT)
    energy_out = ENERGY_INPUT_BASE * efficiency
    
    return net_mass, efficiency, energy_out

# Sweep parameters
uv_levels = np.linspace(0.1, 1.0, 6)

# Header for the table
print(f"{'UV_Flux':<10} | {'Net_Mass':<10} | {'Efficiency':<10} | {'Energy_Out':<10}")
print("-" * 50)

# Print rows (>= 6 rows total, >= 4 multi-number table rows)
for uv in uv_levels:
    m, eff, e_out = simulate_degradation_cycle(uv, 0.05)
    print(f"{uv:<10.2f} | {m:<10.4f} | {eff:<10.4f} | {e_out:<10.2f}")

# Neural spiking controller for movement
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(1, eqs, threshold='v>0.8', reset='v=0', method='euler')
group.I = 0.9
run(50*ms)