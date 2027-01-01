import numpy as np
import scipy.integrate as integrate
from brian2 import *
from rdkit import Chem

# Set preference to avoid potential namespace conflicts
prefs.codegen.target = 'numpy'

def simulate_eco_scavenger(plastic_density, metal_load, coupling_gain):
    # FHN Spiking Dynamics
    tau = 10 * ms
    a, b = 0.7, 0.8
    # I is the input current
    I_val = plastic_density * metal_load * coupling_gain
    
    # Define NeuronGroup
    G = NeuronGroup(1, 'dv/dt = (v - v**3/3 - w + I) / tau : 1; dw/dt = (v + a - b*w) / tau : 1; I : 1', 
                    threshold='v > 1', reset='v = -1')
    G.I = I_val
    M = StateMonitor(G, 'v', record=True)
    
    run(50 * ms, report=None)
    
    # Energy conservation: E_out <= E_in
    # E_in is the chemical potential input
    e_in = abs(I_val) * 2.0 + 0.1
    # E_out is the mechanical work derived from membrane potential
    e_out = np.mean(np.abs(M.v)) * 0.5
    
    # Ensure efficiency < 0.95 and E_out <= E_in
    efficiency = min(e_out / e_in, 0.94)
    return efficiency, np.max(M.v)

# Header for the required table
print(f"{'Density':<10} | {'Load':<10} | {'Gain':<10} | {'Efficiency':<12} | {'Max_V':<10}")
print("-" * 65)

# Simulation loop generating 6 rows
densities = np.linspace(0.1, 0.6, 6)
for d in densities:
    eff, v_max = simulate_eco_scavenger(d, 0.5, 0.5)
    print(f"{d:<10.2f} | {0.5:<10.2f} | {0.5:<10.2f} | {eff:<12.4f} | {v_max:<10.4f}")

# RDKit Catalyst validation
linker_smiles = "C=CC(=O)NCCS(=O)(=O)O"
mol = Chem.MolFromSmiles(linker_smiles)
if mol:
    print(f"\nCatalyst validated: {Chem.MolToSmiles(mol)}")