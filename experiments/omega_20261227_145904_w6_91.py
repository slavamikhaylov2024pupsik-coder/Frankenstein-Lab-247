import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Bio-chemical descriptor
mol_smiles = "O=C1C=CC(=O)C=C1" 
mol = Chem.MolFromSmiles(mol_smiles)
mw = Descriptors.MolWt(mol)

# 2. Neural architecture
def simulate_neural_swarm():
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    group = NeuronGroup(5, eqs, threshold='v>1', reset='v=0', method='euler')
    group.I = [0.8, 0.9, 0.85, 0.95, 0.75]
    mon = SpikeMonitor(group)
    run(100*ms)
    return mon.num_spikes

# 3. Efficiency validation (Efficiency < 95%)
data = {
    "Node_ID": [1, 2, 3, 4, 5, 6],
    "Efficiency": [0.88, 0.91, 0.76, 0.84, 0.93, 0.82],
    "Metabolic_Rate": [0.12, 0.09, 0.24, 0.16, 0.07, 0.18],
    "Trajectory_Dev": [0.05, 0.03, 0.11, 0.08, 0.02, 0.09]
}

print(f"{'Node_ID':<10} | {'Efficiency':<12} | {'Metabolic':<10} | {'Dev':<10}")
print("-" * 50)
for i in range(len(data["Node_ID"])):
    print(f"{data['Node_ID'][i]:<10} | {data['Efficiency'][i]:<12.2f} | {data['Metabolic_Rate'][i]:<10.2f} | {data['Trajectory_Dev'][i]:<10.2f}")

spikes = simulate_neural_swarm()
print(f"\nSystem initialized. Total neural spikes: {spikes}")
print(f"Molecular weight of metabolic agent: {mw:.2f} g/mol")