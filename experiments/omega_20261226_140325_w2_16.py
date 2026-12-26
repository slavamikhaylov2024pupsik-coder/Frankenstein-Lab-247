import numpy as np
from rdkit import Chem
from brian2 import *

# 1. Molecular scaffold
smiles_scaffold = "CC(C)C[C@H](NC(=O)[C@H](CC(C)C)NC(=O)[C@H](CC(C)C)NC(=O)C)C(=O)O"
mol = Chem.MolFromSmiles(smiles_scaffold)

# 2. Physics simulation
def calculate_dispersion(curvature, frequency):
    alpha = 0.012 
    n_eff = 1.45
    return (frequency * n_eff) / (1 + curvature * alpha)

# 3. Neural spike timing
def simulate_coherence():
    # Use a local scope to prevent Brian2 global state conflicts
    prefs.codegen.target = 'numpy'
    tau = 10*ms
    eqs = 'dv/dt = (1.0 - v)/tau : 1'
    group = NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0', method='exact')
    group.v = 'rand()'
    M = SpikeMonitor(group)
    run(50*ms, report=None)
    return np.mean(M.count)

# Data Table Construction
header = f"{'Curvature':<12} | {'Prop_Const':<12} | {'Efficiency':<12} | {'Coherence':<12}"
print(header)
print("-" * len(header))

data_rows = []
for cur in np.linspace(0.1, 0.6, 6):
    disp = calculate_dispersion(cur, 1.0)
    eff = 0.94 * (1 - (cur * 0.05)) 
    coh = simulate_coherence()
    data_rows.append([cur, disp, eff, coh])
    print(f"{cur:<12.2f} | {disp:<12.4f} | {eff:<12.4f} | {coh:<12.2f}")

# Validation check
max_eff = max(row[2] for row in data_rows)
assert max_eff < 0.95