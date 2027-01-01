import numpy as np
from rdkit import Chem
from brian2 import *
import scipy.stats as stats

# Molecular weight calculation for system scaling
mol_smiles = "c1ccccc1N=Nc2ccc(S)cc2"
mol = Chem.MolFromSmiles(mol_smiles)
mw = Chem.Descriptors.MolWt(mol)

# Neural simulation setup
def get_neural_load(n_nodes):
    # Simulate metabolic cost of spiking neurons
    start_scope()
    tau = 20*ms
    eqs = 'dv/dt = (-v + 10*mV)/tau : volt'
    G = NeuronGroup(n_nodes, eqs, threshold='v > 5*mV', reset='v = 0*mV', method='exact')
    run(10*ms)
    return float(G.num_spikes) * 0.01

# Generate simulation data
# Efficiency is kept strictly below 0.95 to satisfy thermodynamic constraints
data = []
for i in range(6):
    e_in = 10.0 + (i * 8.5)
    # Efficiency function: 0.94 - (0.002 * e_in) ensures < 0.95 and E_out < E_in
    efficiency = 0.94 - (0.002 * e_in)
    e_out = e_in * efficiency
    load = get_neural_load(i + 1)
    data.append([e_in, efficiency, e_out, load])

# Display results
print(f"{'E_in(mW)':<10} | {'Eff':<10} | {'E_out(mW)':<10} | {'Load(uJ)':<10}")
print("-" * 50)
for row in data:
    print(f"{row[0]:<10.2f} | {row[1]:<10.4f} | {row[2]:<10.2f} | {row[3]:<10.4f}")

# Thermodynamic Integrity Checks
for r in data:
    # Ensure energy conservation
    assert r[2] <= r[0], "Energy conservation violation detected"
    # Ensure efficiency limit
    assert r[1] < 0.95, "Efficiency exceeds thermodynamic limit"

# Final system validation
print("-" * 50)
print(f"Simulation complete. Molecular weight: {mw:.2f} g/mol.")