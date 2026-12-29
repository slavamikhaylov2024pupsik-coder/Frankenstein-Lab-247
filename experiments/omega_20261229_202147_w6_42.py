import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors
import pandas as pd

# Define SMILES for the biosensor ligand
smiles_ligand = "C1(C(N(C(=O)CS1)C)C(=O)O)C"
mol = Chem.MolFromSmiles(smiles_ligand)
mw = Descriptors.MolWt(mol)

# Spiking node simulation parameters (Energy balance: E_out <= E_in)
E_in_joules = 0.5
efficiency = 0.82
nodes = 100

def simulate_node_dynamics(input_rate):
    # Brian2 simulation setup
    tau = 10*b2.ms
    eqs = 'dv/dt = (I - v)/tau : 1'
    group = b2.NeuronGroup(nodes, eqs, threshold='v>1', reset='v=0')
    group.v = 'rand()'
    
    # Energy consumption calculation
    energy_consumed = (input_rate * nodes * 0.001) / efficiency
    return energy_consumed

# Generate sweep table
data = []
for i in range(1, 7):
    rate = i * 10.0
    cons = simulate_node_dynamics(rate)
    valid = cons <= E_in_joules
    data.append([i, rate, cons, valid, mw])

df = pd.DataFrame(data, columns=['Step', 'Input_Hz', 'E_Consumed', 'Energy_Valid', 'Mol_Weight'])
print(df.to_string(index=False))

# Constraint validation
assert efficiency < 0.95, "Efficiency violates thermal safety bounds"
assert all(df['Energy_Valid']), "Energy conservation violation detected"