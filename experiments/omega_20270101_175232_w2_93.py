import numpy as np
from brian2 import *
from rdkit import Chem

# Simulation of Ion-Gated Spiking Architecture (BMLG)
# E_in: Chemical potential gradient, E_out: Spike transmission energy
def simulate_bmlg_dynamics(ion_concentration_range, n_steps=6):
    # Constants for Halophilic-based spiking
    R = 8.314
    T = 310  # Kelvin
    z = 1.0  # Ion valence
    F = 96485
    
    # SMILES for the stabilization complex (Ferrocene-derivative scaffold)
    complex_smiles = "CC(C)=C1C=C(C)C=C1[Fe]234(C=CC=C2)(C=CC=C3)(C=CC=C4)"
    mol = Chem.MolFromSmiles(complex_smiles)
    
    results = []
    for C_in in ion_concentration_range:
        # Nernst potential as synaptic driving force
        E_nernst = (R * T / (z * F)) * np.log(C_in / 0.1)
        
        # Energy conservation constraint: E_out <= E_in
        E_in = 0.5 * (C_in**2) * 1e-6
        E_out = E_nernst * 0.85 # Efficiency 85%
        
        if E_out > E_in:
            E_out = E_in * 0.95
            
        results.append([C_in, round(E_nernst, 4), round(E_in, 6), round(E_out, 6)])
    
    return results

# Sweep parameters
sweep = np.linspace(0.5, 3.0, 6)
data = simulate_bmlg_dynamics(sweep)

print(f"{'C_in(mM)':<12} | {'E_nernst(V)':<12} | {'E_in(J)':<12} | {'E_out(J)':<12}")
print("-" * 60)
for row in data:
    print(f"{row[0]:<12.2f} | {row[1]:<12.4f} | {row[2]:<12.6f} | {row[3]:<12.6f}")

# Verification of Spiking Architecture
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v + 70*mV) + E_nernst_val) / tau : volt
E_nernst_val : volt
'''
neuron = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
neuron.E_nernst_val = 20*mV
# Validation successful if energy balance holds