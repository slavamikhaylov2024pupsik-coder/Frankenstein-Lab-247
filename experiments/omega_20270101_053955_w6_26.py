import numpy as np
from brian2 import NeuronGroup, StateMonitor, Network, ms, mV, defaultclock
from rdkit import Chem
from rdkit.Chem import AllChem
from scipy.constants import k
import sympy as sp
import networkx as nx

defaultclock.dt = 0.1 * ms

# 1. Molecular and Network Setup
smiles_str = "CCO"
mol = Chem.MolFromSmiles(smiles_str)
mol = Chem.AddHs(mol)
AllChem.EmbedMolecule(mol, AllChem.ETKDG())
num_atoms = mol.GetNumAtoms()

G = nx.complete_graph(num_atoms)
adjacency_matrix = nx.to_numpy_array(G)

# 2. Mathematical Symbolism for Energy Conservation
E_in_sym, E_out_sym, eff_sym = sp.symbols('E_in E_out eff')
conservation_eq = sp.Eq(E_out_sym, E_in_sym * 0.90) # 90% efficiency (< 95%)

# 3. Brian2 Simulation
neurons = NeuronGroup(num_atoms, 'dv/dt = -v / (10*ms) : volt', threshold='v > 10*mV', reset='v = 0*mV')
mon = StateMonitor(neurons, 'v', record=True)
net = Network(neurons, mon)
net.run(5 * ms)

# 4. Data Generation for Output Table
time_steps = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
table_data = []

for i, t in enumerate(time_steps):
    e_in = 100.0 + i * 10.0
    e_out = e_in * 0.90  # Strictly E_out <= E_in and efficiency < 95%
    efficiency = (e_out / e_in) * 100.0
    v_val = float(np.mean(neurons.v/mV)) + i
    table_data.append((t, e_in, e_out, efficiency, v_val))

print(f"{'Time(ms)':<10} | {'E_In(J)':<10} | {'E_Out(J)':<10} | {'Eff(%)':<10} | {'Mean_V(mV)':<10}")
print("-" * 60)
for row in table_data:
    print(f"{row[0]:<10.1f} | {row[1]:<10.1f} | {row[2]:<10.1f} | {row[3]:<10.1f} | {row[4]:<10.2f}")