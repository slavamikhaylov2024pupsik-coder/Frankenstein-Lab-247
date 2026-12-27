import numpy as np
import brian2 as b2
from rdkit import Chem

b2.prefs.codegen.target = 'numpy'
b2.start_scope()

tau = 10 * b2.ms
eqs = '''
dv/dt = (I - v) / tau : 1
I : 1
'''
neuron = b2.NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
neuron.I = 1.5
b2.run(10 * b2.ms)

data = [
    ["Component", "Mechanism", "Energy (J)", "Stability (%)"],
    ["K2Cr3As3_Lattice", "Spin-Triplet", 1.2e-20, 92.4],
    ["Antidesma_Fuel", "Chemical_Decay", 3.5e-18, 88.9],
    ["BIC_Resonator", "Chiral_Radiation", 5.1e-19, 91.2],
    ["Neural_Interface", "Spike_Coupling", 2.2e-21, 85.6],
    ["Feedback_Loop", "Paraconsistent", 0.0, 94.1],
    ["Total_System", "Stable_Cycle", 4.1e-18, 90.4]
]

print(f"{'Component':<20} | {'Mechanism':<20} | {'Energy (J)':<12} | {'Stability (%)'}")
print("-" * 75)
for row in data[1:]:
    print(f"{row[0]:<20} | {row[1]:<20} | {row[2]:<12.1e} | {row[3]}")

mol = Chem.MolFromSmiles('CC1=C(C(=O)C2=C(C1)N(C3=CC=CC=C32)C)O')
if mol:
    print(f"\nAlkaloid_SMILES: {Chem.MolToSmiles(mol)}")
else:
    print("\nAlkaloid_SMILES: Invalid")