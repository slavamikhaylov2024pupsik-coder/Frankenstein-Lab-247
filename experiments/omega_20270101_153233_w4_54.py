import numpy as np
import pandas as pd
from brian2 import *
from rdkit import Chem

# Physics Constants
E_IN = 1000.0  # Joules
EFFICIENCY_LIMIT = 0.95

def simulate_synthesis(polymer_molar_mass, metabolic_rate):
    # E_out = (E_in * efficiency) - metabolic_loss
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
data = []
for i in range(1, 7):
    mol_mass = 100 * i
    met_rate = 50 * i
    e_out = simulate_synthesis(mol_mass, met_rate)
    data.append([i, mol_mass, met_rate, round(e_out, 2), e_out <= E_IN, (e_out/E_IN) < EFFICIENCY_LIMIT])

df = pd.DataFrame(data, columns=["Step", "Polymer_Mass", "Metabolism", "Energy_Out", "E_Conserved", "Efficiency_Valid"])
print(df.to_string(index=False))

# Chemical representation of potential substrate linkage (SMILES)
# Linking degraded microplastic (C-chain) with mineral binder
substrate_smiles = "CCCCCCCCCC(=O)O[Si](O)(O)O"
mol = Chem.MolFromSmiles(substrate_smiles)
if mol:
    print(f"\nConstructed Molecule SMILES: {Chem.MolToSmiles(mol)}")