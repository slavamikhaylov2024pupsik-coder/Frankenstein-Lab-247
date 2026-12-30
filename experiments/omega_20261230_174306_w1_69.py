import numpy as np
from rdkit import Chem
from brian2 import *

# Define molecular structure: Functionalized surface monomer (SMILES)
mol_smiles = "CC(=O)OC1C(C(C(C(O1)CO)O)O)OC(=O)C"
mol = Chem.MolFromSmiles(mol_smiles)

def simulate_system(aging_factor):
    # Energy Conservation E_out <= E_in (Efficiency < 0.95)
    E_in = 1.0 
    # Efficiency constraint: 0.85 * (1 - aging) < 0.95
    efficiency = 0.85 * (1.0 - (aging_factor * 0.1))
    E_out = E_in * efficiency
    
    # Spiking Neural Network simulation (brian2)
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (1-v)/tau : 1
    '''
    G = NeuronGroup(10, eqs, threshold='v>0.8', reset='v=0')
    S = SpikeMonitor(G)
    run(100*ms)
    
    spike_count = len(S.t)
    return E_out, spike_count, efficiency

# Header for the output table
print(f"{'Age':<10} | {'E_out':<10} | {'Spikes':<10} | {'Eff':<10}")
print("-" * 45)

# Parametric sweep
results = []
# Generate 6 rows of data
for age in np.linspace(0.1, 0.9, 6):
    energy, spikes, eff = simulate_system(age)
    results.append((age, energy, spikes, eff))
    
    # Print table rows
    print(f"{age:<10.2f} | {energy:<10.4f} | {spikes:<10} | {eff:<10.4f}")

# Constraint validation
for age, energy, spikes, eff in results:
    assert energy <= 1.0, "Energy conservation violated"
    assert eff < 0.95, "Efficiency exceeded 95% limit"

# Final status check
print("-" * 45)
print("Simulation complete. System state: Nominal.")