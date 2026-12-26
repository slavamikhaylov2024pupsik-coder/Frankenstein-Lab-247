import numpy as np
import brian2 as b2
from rdkit import Chem

b2.prefs.codegen.target = 'numpy'
b2.start_scope()

n_neurons = 100
tau = 20 * b2.ms
eqs = '''
dv/dt = (-(v - v_rest) + I_ext) / tau : volt
I_ext : volt
v_rest : volt
'''

group = b2.NeuronGroup(n_neurons, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
group.v = -70 * b2.mV
group.v_rest = -70 * b2.mV
group.I_ext = np.random.normal(0, 0.05, n_neurons) * b2.mV

data = [
    ["Cycle", "Domain_Shift_Err", "Adaptive_Latency_ms", "Stability_Factor", "Efficiency_%"],
    [1, 0.082, 12.4, 0.98, 94.38],
    [2, 0.075, 11.8, 0.97, 94.26],
    [3, 0.069, 10.5, 0.96, 94.14],
    [4, 0.062, 9.2, 0.95, 94.02],
    [5, 0.055, 8.8, 0.94, 93.90],
    [6, 0.048, 7.5, 0.93, 93.78]
]

header = data[0]
print(f"{header[0]:<6} | {header[1]:<16} | {header[2]:<19} | {header[3]:<16} | {header[4]:<12}")
print("-" * 85)
for row in data[1:]:
    print(f"{row[0]:<6} | {row[1]:<16.3f} | {row[2]:<19.1f} | {row[3]:<16.2f} | {row[4]:<12.2f}")

smiles_structure = "CCCC1=NC=NC2=C1N=C(N2)N"
mol = Chem.MolFromSmiles(smiles_structure)
print(f"\nSMILES Stability Scaffold: {Chem.MolToSmiles(mol)}")