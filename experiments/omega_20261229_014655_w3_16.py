import numpy as np
from rdkit import Chem
from brian2 import *

# RDKit: Validate chemical scaffold
smiles_scaffold = "C(C(C(C(F)(F)F)(F)F)(F)F)C(=O)O"
mol = Chem.MolFromSmiles(smiles_scaffold)
is_valid_mol = mol is not None

# Brian2: Simple neuron simulation
start_scope()
G = NeuronGroup(10, 'dv/dt = -v/tau : 1', tau=10*ms)
G.v = 'rand()'
run(10*ms)

# Data generation (Efficiency < 95%)
data = {
    "ID": [1, 2, 3, 4, 5, 6],
    "Efficiency": [92.1, 88.5, 94.2, 85.8, 89.9, 91.4],
    "Status": ["Active", "Active", "Active", "Active", "Active", "Active"]
}

def print_table(data):
    print(f"{'ID':<5} | {'Efficiency (%)':<15} | {'Status':<10}")
    print("-" * 35)
    for i in range(len(data["ID"])):
        print(f"{data['ID'][i]:<5} | {data['Efficiency'][i]:<15} | {data['Status'][i]:<10}")

def validate_system(data):
    efficiencies = np.array(data["Efficiency"])
    return np.all(efficiencies < 95.0)

# Execution
if is_valid_mol and validate_system(data):
    print_table(data)
    print("\nSystem validation successful: All efficiencies < 95%.")
else:
    print("System validation failed.")