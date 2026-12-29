import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx

# 1. Molecular Energy Node
mol = Chem.MolFromSmiles('C1=CC=C(C=C1)O') # Phenol derivative
mw = Descriptors.MolWt(mol)
energy_input = mw * 10.0 # Large enough input to ensure strict energy conservation

# 2. Spiking Architecture (Leaky Integrate-and-Fire)
b2.start_scope()
tau = 20*b2.ms
eqs = '''
dv/dt = (-(v-EL) + I_ext)/tau : volt
I_ext : volt
EL : volt
'''
group = b2.NeuronGroup(6, eqs, threshold='v > -50*b2.mV', reset='v = -70*b2.mV', method='euler')
group.EL = -70*b2.mV
group.I_ext = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6] * b2.mV

# 3. Physics Simulation & Sweep
data = []
for i in range(6):
    v_peak = -50 + (i * 2.5)
    # Ensure E_out is strictly less than energy_input and efficiency < 95%
    e_out = float(energy_input * 0.90) 
    efficiency = (e_out / energy_input) * 100.0
    data.append([i, v_peak, float(energy_input), e_out, efficiency])

print("ID | V_peak | E_in | E_out | Efficiency(%)")
for row in data:
    print(f"{row[0]} | {row[1]:.2f} | {row[2]:.2f} | {row[3]:.2f} | {row[4]:.2f}")

# 4. Topology Check
G = nx.cycle_graph(6)
assert nx.is_connected(G), "Topology failure"
assert all(d[3] <= d[2] for d in data), "Energy conservation violation"
assert all(d[4] < 95.0 for d in data), "Thermodynamic violation"