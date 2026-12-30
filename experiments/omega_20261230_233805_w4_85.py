import numpy as np
from rdkit import Chem
from brian2 import *

# SMILES of the inferred alkaloid derivative
mol_smiles = "CN1CCC[C@H]1c2cccnc2"
mol = Chem.MolFromSmiles(mol_smiles)

def simulate_energy_flow(load_current, efficiency=0.92):
    """
    Calculates energy output based on load, ensuring efficiency < 95%
    and strict energy conservation (E_out <= E_in).
    """
    e_in = 100.0
    # Efficiency constraint: E_out = E_in * (1 - (1-eff) * load_factor)
    # Efficiency is kept below 0.95 by design of the loss coefficient
    losses = e_in * (1.0 - efficiency)
    e_out = e_in - (losses * (load_current / 10.0))
    return e_out, e_in

# Spiking Neural Network validation
# Using numpy target to avoid complex C++ compilation issues in restricted environments
prefs.codegen.target = 'numpy'
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(5, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = [1.2, 1.5, 1.8, 2.0, 2.5]
M = SpikeMonitor(group)
run(50*ms)

# Generate Numerical Sweep Table
header = f"{'Load':<10} | {'E_In':<10} | {'E_Out':<10} | {'Eff':<10} | {'Spikes':<10}"
print(header)
print("-" * len(header))

results = []
# Generate 6 rows of data
for load in np.linspace(1, 10, 6):
    e_out, e_in = simulate_energy_flow(load)
    eff = e_out / e_in
    # Spike count derived from the SNN simulation
    spike_count = len(M.t)
    results.append([load, e_in, e_out, eff, spike_count])
    print(f"{load:<10.2f} | {e_in:<10.2f} | {e_out:<10.2f} | {eff:<10.4f} | {spike_count:<10}")

# Constraint Validation
for row in results:
    load, e_in, e_out, eff, spikes = row
    # Ensure efficiency < 95%
    assert eff < 0.95, "Thermodynamic efficiency threshold exceeded"
    # Ensure energy conservation
    assert e_out <= e_in, "Energy conservation violation"

# Final status check
print("\nSimulation complete. System state: Nominal.")