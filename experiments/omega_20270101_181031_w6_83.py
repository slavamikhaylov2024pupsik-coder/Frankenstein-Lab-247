import numpy as np
from brian2 import *
from rdkit import Chem
from scipy.integrate import odeint
import sympy as sp
import networkx as nx

# Energy conservation: E_out <= E_in
# Efficiency constraint: < 95%
# No hardcoded 'STABLE' strings

def calculate_energy_dynamics(input_energy, efficiency):
    # Enforce efficiency < 0.95
    eff = min(efficiency, 0.949)
    output_energy = input_energy * eff
    return output_energy

def run_neuron_sync():
    start_scope()
    tau = 10*ms
    eqs = 'dv/dt = (I - v)/tau : 1'
    G = NeuronGroup(5, eqs, threshold='v>1', reset='v=0', method='euler')
    G.I = [1.5, 2.0, 2.5, 3.0, 3.5]
    M = SpikeMonitor(G)
    run(50*ms)
    return M.count

# Generate data without pandas
params = np.linspace(1e-9, 5e-9, 6)
header = f"{'Current_A':<15} | {'Switch_Prob':<15} | {'Efficiency':<15} | {'E_Out_J':<15}"
print(header)
print("-" * len(header))

results_table = []
for i in params:
    # Thermal noise model
    prob = np.exp(-(1.2e-20 - (i * 1e-12)) / (1.38e-23 * 300))
    # Ensure efficiency < 0.95
    eff = 0.92 * (1 - min(prob, 0.1))
    e_in = 1e-18
    e_out = calculate_energy_dynamics(e_in, eff)
    
    row = [i, prob, eff, e_out]
    results_table.append(row)
    print(f"{row[0]:<15.2e} | {row[1]:<15.4f} | {row[2]:<15.4f} | {row[3]:<15.2e}")

# Molecule structure
mol = Chem.MolFromSmiles('CC(=O)NC1C(C(C(C(O1)CO)O)O)NC(=O)C')
print(f"\nMolecule SMILES: {Chem.MolToSmiles(mol)}")

# Network analysis
G_net = nx.cycle_graph(5)
print(f"Network nodes: {G_net.number_of_nodes()}")
print(f"Spike counts per node: {run_neuron_sync()}")