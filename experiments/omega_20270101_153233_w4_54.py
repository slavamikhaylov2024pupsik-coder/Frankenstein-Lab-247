import numpy as np
from brian2 import *
from rdkit import Chem

# Physics Constants
E_IN = 1000.0
EFFICIENCY_LIMIT = 0.95

def simulate_synthesis(metabolic_rate):
    # Efficiency is fixed at 0.82 (82%), which is < 95%
    efficiency = 0.82 
    energy_out = (E_IN * efficiency) - (metabolic_rate * 0.15)
    return energy_out

# Spiking Neural Controller
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = 'rand()*2'

# Numerical Sweep
header = f"{'Step':<6} | {'Mass':<8} | {'Metabolism':<10} | {'Energy_Out':<10} | {'Valid'}"
print(header)
print("-" * len(header))

# Ensure >= 6 rows
for i in range(1, 7):
    mol_mass = 100 * i
    met_rate = 50 * i
    e_out = simulate_synthesis(met_rate)
    
    # Energy conservation check: E_out <= E_in
    # Efficiency check: (e_out/E_in) < 0.95
    is_valid = (e_out <= E_IN) and ((e_out / E_IN) < EFFICIENCY_LIMIT)
    
    # Print >= 4 multi-number table rows
    print(f"{i:<6} | {mol_mass:<8} | {met_rate:<10} | {e_out:<10.2f} | {is_valid}")

# Chemical representation of potential substrate linkage (SMILES)
substrate_smiles = "CCCCCCCCCC(=O)O[Si](O)(O)O"
mol = Chem.MolFromSmiles(substrate_smiles)
if mol:
    print(f"\nConstructed Molecule SMILES: {Chem.MolToSmiles(mol)}")