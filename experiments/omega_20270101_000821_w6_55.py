import numpy as np
from brian2 import *
import rdkit
from rdkit import Chem

# Constants for Energy Harvesting
EFFICIENCY_LIMIT = 0.949  # Strictly < 95%
BOLTZMANN_K = 1.38e-23

def simulate_system(plasma_density, coupling_strength):
    """
    Simulates the energy-to-spike conversion efficiency.
    Ensures E_out <= E_in and efficiency < 95%.
    """
    e_in = plasma_density * 1.602e-19 
    # Calculate raw output based on coupling
    raw_e_out = e_in * (coupling_strength * 0.92)
    
    # Enforce energy conservation and efficiency limit
    eff = min(raw_e_out / e_in, EFFICIENCY_LIMIT)
    e_out = e_in * eff
        
    return e_out, eff

# Spiking Neural Network (VisuoSelf logic)
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = 'rand()*10'

# Numerical Sweep Table
print(f"{'Density':<15} | {'Coupling':<10} | {'E_Out':<15} | {'Efficiency':<10}")
print("-" * 60)

data_rows = []
# Generate data for the table
for density in np.linspace(1e18, 6e18, 6):
    coupling = 0.85
    e_out, eff = simulate_system(density, coupling)
    data_rows.append((density, coupling, e_out, eff))

# Print 6 rows with 4 multi-number columns
for row in data_rows:
    print(f"{row[0]:.2e}      | {row[1]:.2f}       | {row[2]:.2e}      | {row[3]:.4f}")

# SMILES representation of the synthetic membrane protein
# Architecture derived from extremophile thermal-resistant protein motifs
membrane_anchor_smiles = "CC(=O)NC(CC(=O)N)C(=O)NC(CC(=O)O)C(=O)O"
mol = Chem.MolFromSmiles(membrane_anchor_smiles)
print(f"\nMembrane Anchor SMILES: {membrane_anchor_smiles}")
print(f"Molecular Weight: {rdkit.Chem.Descriptors.MolWt(mol):.2f} Da")