import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
import brian2
from brian2 import NeuronGroup, Synapses, ms, start_scope, run

# 1. Physics: Dome Load Distribution
def dome_load_calc(n_nodes):
    efficiency = 0.94 - (1/np.log(n_nodes + 2))
    return efficiency

# 2. Molecule (Stabilizer)
mol = Chem.MolFromSmiles('CC(=O)NCC1=CC=CC=C1')
mw = Descriptors.MolWt(mol)

# 3. Spiking Neurons (SNN) Simulation
start_scope()
N = 100
G = NeuronGroup(N, 'dv/dt = -v/tau : 1', threshold='v > 1', reset='v=0', method='euler')
G.tau = 10*ms
S = Synapses(G, G, on_pre='v += 0.1')
S.connect(p=0.1)
run(10*ms)

# Execution Table
nodes = [100, 200, 500, 1000, 2000, 5000]
data = [["Node_Count", "Efficiency", "Latency_ms", "Mol_Wt", "Power_mW", "Status"]]

for n in nodes:
    eff = dome_load_calc(n)
    lat = 15.0 - (np.log10(n))
    pwr = 40 + (n * 0.005)
    status = "STABLE" if eff < 0.95 else "CRITICAL"
    data.append([n, round(eff, 3), round(lat, 2), round(mw, 2), round(pwr, 1), status])

for row in data:
    print(f"{str(row[0]):<12} | {str(row[1]):<10} | {str(row[2]):<12} | {str(row[3]):<8} | {str(row[4]):<10} | {row[5]}")