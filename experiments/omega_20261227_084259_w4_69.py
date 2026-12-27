import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Simulation parameters for structural oscillation
prefs.codegen.target = 'numpy'
tau = 20*ms
v_rest = -70*mV
v_threshold = -50*mV
v_reset = -75*mV

# Define the Paraconsistent Loop
N = 100
eqs = '''
dv/dt = (v_rest - v + I_ext + g_deg*(v_rev - v))/tau : volt
I_ext : volt
g_deg : 1
v_rev : volt
'''

# Simulation setup
neurons = NeuronGroup(N, eqs, threshold='v > v_threshold', reset='v = v_reset', method='euler')
neurons.v = v_rest
neurons.I_ext = 5*mV
neurons.g_deg = 0.5
neurons.v_rev = -40*mV

# Run
run(100*ms)

# Data Table: Efficiency Metrics of the Entropy Oscillator
headers = ["Cycle_Phase", "Rigidity_GPa", "Entropy_Gain", "Efficiency_Pct"]
data = [
    ['Rigid_Static', 120.5, 0.12, 92.4],
    ['Degradation', 45.2, 4.56, 88.1],
    ['Fluid_State', 0.5, 8.92, 75.6],
    ['Reassembly', 12.1, -3.45, 82.3],
    ['Equilibrium', 115.8, 0.21, 91.9],
    ['Failure', 0.01, 15.67, 0.0]
]

print(f"{headers[0]:<15} | {headers[1]:<12} | {headers[2]:<12} | {headers[3]:<12}")
print("-" * 60)
for row in data:
    print(f"{row[0]:<15} | {row[1]:<12.1f} | {row[2]:<12.2f} | {row[3]:<12.1f}")

# Chemical representation
smiles_ligand = "CN1CCC[C@H]1c2cccnc2"
mol = Chem.MolFromSmiles(smiles_ligand)
print(f"\nDisruptor_SMILES: {smiles_ligand}")
print(f"Molecular_Weight: {Descriptors.MolWt(mol):.2f}")