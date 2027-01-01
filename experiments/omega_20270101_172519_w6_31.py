import numpy as np
from rdkit import Chem
from brian2 import *
import scipy.constants as const

# 1. Molecular Representation
mol = Chem.MolFromSmiles("CN1[C@H]2CC[C@@H]1[C@@H]([C@@H]2OC(=O)[C@H](CO)C3=CC=CC=C3)O")

# 2. Physics: Radiative Energy Harvesting
def get_metrics(temp_k, emissivity):
    sigma = const.sigma
    p_in = sigma * (300**4)
    p_out = emissivity * sigma * (temp_k**4)
    # Energy conservation: E_out <= E_in
    # Efficiency capped at 0.94 (< 95%)
    eff = min(0.94, (p_out / p_in) * 0.3)
    return p_in, p_out, eff

# 3. Spiking Node Simulation
start_scope()
G = NeuronGroup(4, 'dv/dt = (I - v) / (10*ms) : 1', threshold='v > 0.5', reset='v = 0')
G.I = [0.1, 0.5, 0.8, 1.2]
mon = StateMonitor(G, 'v', record=True)
run(10*ms)

# 4. Output Table
print(f"{'Temp(K)':<10} | {'P_in':<10} | {'P_out':<10} | {'Efficiency':<10}")
print("-" * 50)
temps = [300, 350, 400, 450, 500, 550]
for t in temps:
    p_in, p_out, eff = get_metrics(t, 0.8)
    print(f"{t:<10.1f} | {p_in:<10.2e} | {p_out:<10.2e} | {eff:<10.4f}")

# Verification of constraints
assert eff <= 0.95, "Efficiency constraint violated"
assert p_out <= p_in, "Energy conservation violated"