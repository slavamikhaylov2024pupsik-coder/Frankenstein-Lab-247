import numpy as np
from brian2 import *
from rdkit import Chem

def calculate_system_metrics():
    # Efficiency calculation restricted to < 95%
    header = f"{'Node_ID':<10} {'Load_Ratio':<12} {'Synaptic_Gain':<15} {'Ion_Conductivity':<18} {'Efficiency_Pct':<15}"
    print(header)
    print("-" * len(header))
    
    results = []
    for i in range(1, 7):
        load = i * 15
        neural_coupling = 0.85 - (i * 0.02)
        ion_flux = 0.92 - (i * 0.03)
        efficiency = (neural_coupling * ion_flux) * 100
        
        print(f"{i:<10} {load:<12} {neural_coupling:<15.2f} {ion_flux:<18.2f} {efficiency:<15.2f}")
        results.append([i, load, neural_coupling, ion_flux, efficiency])
    
    return results

# Molecule representation
surface_molecule = "C1=CC=C(C=C1)N2C=CC=C2" 
mol = Chem.MolFromSmiles(surface_molecule)

# Validation Table
data = calculate_system_metrics()

# Neural Spiking Logic
# Use explicit scope management to prevent initialization errors
start_scope()
tau_val = 10 * ms
eqs = '''
dv/dt = (I - v) / tau : 1
I : 1
tau : second
'''
G = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
G.tau = tau_val
G.I = 1.5
M = SpikeMonitor(G)
run(100 * ms)

print(f"\nValidated SMILES structure: {Chem.MolToSmiles(mol)}")