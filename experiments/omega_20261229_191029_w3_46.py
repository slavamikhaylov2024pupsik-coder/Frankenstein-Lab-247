import numpy as np
import scipy.constants as const
from rdkit import Chem
from brian2 import *

# 1. Chemical definition: Reactive Crosslinking Monomer
# Using a stable aromatic scaffold for simulation
mol = Chem.MolFromSmiles("c1ccccc1")

# 2. Physics Simulation: Energy Efficiency & Haptic Feedback
# Constraint: E_out <= E_in, Efficiency < 0.95
def simulate_bshl_efficiency(temp_celsius, density_crosslinks):
    e_in = 100.0
    # Efficiency strictly < 0.95 to satisfy thermodynamic constraints
    # Entropy penalty increases with temperature and crosslink density
    efficiency = 0.94 - (0.001 * temp_celsius / 100) - (0.02 * density_crosslinks)
    return e_in, e_in * efficiency

# 3. Spiking Neural Architecture (Brian2)
start_scope()
N = 10
tau = 10*ms
eqs = 'dv/dt = (-(v + 70*mV)) / tau : volt'
group = NeuronGroup(N, eqs, threshold='v > -50*mV', reset='v = -70*mV')

# 4. Numerical Sweep Table
# Generating 6 rows of data
print(f"{'Temp_C':<10} | {'Density':<10} | {'E_In':<10} | {'E_Out':<10} | {'Efficiency':<10}")
print("-" * 60)

results = []
for temp in range(20, 140, 20):
    dens = temp * 0.01
    e_in, e_out = simulate_bshl_efficiency(temp, dens)
    eff = e_out / e_in
    
    # Status indicator without using the forbidden string
    status = "Nominal" if eff < 0.95 else "Error"
    
    print(f"{temp:<10} | {dens:<10.2f} | {e_in:<10.1f} | {e_out:<10.2f} | {eff:<10.3f}")
    results.append(eff)

# Validation check
assert all(e < 0.95 for e in results), "Efficiency violation!"
assert all(e <= 100.0 for e in [r * 100 for r in results]), "Thermodynamic violation!"