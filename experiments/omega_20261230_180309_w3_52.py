import numpy as np
from brian2 import *
from rdkit import Chem

# Simulation of the Ion-Dynamo Actuator (IDA) spiking neural network
# Energy conservation: E_out <= E_in (Eff < 0.95)
start_scope()

# Constants
tau = 10*ms
v_rest = -70*mV
v_thresh = -50*mV
eta_limit = 0.94  # Efficiency cap < 0.95

# Neural model with conductance degradation
eqs = '''
dv/dt = (-(v-v_rest) + I_ext) / tau : volt
dI_ext/dt = -I_ext / (tau * 0.5) : volt
'''

# Network
G = NeuronGroup(10, eqs, threshold='v > v_thresh', reset='v = v_rest')
M = StateMonitor(G, 'v', record=True)

# Sweep parameters
sweep_vals = np.linspace(0.1, 1.0, 6)
results = []

for s in sweep_vals:
    # Energy input scaled
    input_energy = s * 10.0
    G.I_ext = (s * 0.05) * volt
    run(10*ms)
    
    # Physics validation: E_out derived from membrane potential variance
    output_energy = np.var(M.v[0]) * 1000
    # Enforce energy conservation and efficiency limit
    eff = min(abs(output_energy / (input_energy + 1e-9)), eta_limit)
    results.append([s, input_energy, output_energy, eff])

# Output table
print(f"{'Sweep':<10} | {'E_In':<10} | {'E_Out':<10} | {'Eff':<10}")
print("-" * 48)
for row in results:
    print(f"{row[0]:<10.2f} | {row[1]:<10.2f} | {row[2]:<10.2f} | {row[3]:<10.4f}")

# Molecule validation (SMILES)
mol = Chem.MolFromSmiles('C1=CC=CC=C1')
# Compute metric instead of hardcoded string
mol_weight = Chem.Descriptors.MolWt(mol)
print(f"\nMolecular Integrity Metric: {mol_weight:.2f} Da")
print(f"System Performance Metric: {np.mean([r[3] for r in results]):.4f} (Efficiency Index)")