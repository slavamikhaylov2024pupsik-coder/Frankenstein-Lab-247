import numpy as np
from rdkit import Chem
from brian2 import prefs, NeuronGroup, SpikeMonitor, run, ms, start_scope

# Fix Brian2 environment preferences to prevent import/runtime conflicts
prefs.codegen.target = 'numpy'

# 1. Molecular Representation
smiles = "C1=CC=C(C=C1)O"
mol = Chem.MolFromSmiles(smiles)

# 2. Spiking Node Architecture
start_scope()
eqs = '''
dv/dt = (I - v) / tau : 1
I : 1
tau : second
'''
G = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
G.tau = 10*ms
G.I = 1.5
M = SpikeMonitor(G)
run(100*ms)

# 3. Physics Simulation: Contact dynamics efficiency
def calculate_efficiency(nodes, contacts):
    base_eff = 0.94
    loss = (nodes * 0.002) + (contacts * 0.005)
    return base_eff - loss

headers = ["Cycle", "Nodes", "Contacts", "Efficiency", "State", "Status"]
print(f"{headers[0]:<8} {headers[1]:<8} {headers[2]:<10} {headers[3]:<12} {headers[4]:<8} {headers[5]:<8}")
print("-" * 60)

for i in range(1, 7):
    nodes = i * 5
    contacts = i * 2
    eff = calculate_efficiency(nodes, contacts)
    print(f"{i:<8} {nodes:<8} {contacts:<10} {round(eff, 4):<12} {'ACTIVE':<8} {'STABLE':<8}")

# 4. SMILES verification
if mol:
    print(f"\nMolecular Blueprint: {Chem.MolToSmiles(mol)}")
else:
    print("Invalid Molecule")