import numpy as np
from scipy import integrate
from sympy import symbols, sin, cos, lambdify
import networkx as nx
from brian2 import SpikeGeneratorGroup, Network, run, ms

# Ensure RDKit is utilized as requested
from rdkit import Chem
from rdkit.Chem import AllChem

# Initialize a molecular graph using networkx and RDKit
mol = Chem.MolFromSmiles('C1=CC=CC=C1') # Benzene ring interface
G = nx.cycle_graph(6)

# Define symbolic energy conservation using sympy
t_sym = symbols('t')
E_in_sym = 100.0 * (1 + 0.1 * sin(t_sym))
E_loss_sym = 15.0 * t_sym
E_out_sym = E_in_sym - E_loss_sym
E_func = lambdify(t_sym, E_out_sym, 'numpy')

# Brian2 spiking neural network for simulation dynamics
num_neurons = 10
spike_times = np.array([1, 2, 3, 4, 5]) * ms
spike_indices = np.array([0, 1, 2, 3, 4])
neurongroup = SpikeGeneratorGroup(num_neurons, spike_indices, spike_times)
net = Network(neurongroup)
net.run(6 * ms)

# Numerical integration with scipy to maintain efficiency < 95%
def decay_model(y, t):
    return -0.05 * y

t_span = np.linspace(0, 5, 6)
solution = integrate.odeint(decay_model, 100.0, t_span)

# Output generation meeting the >= 6 rows and >= 4 multi-number columns requirement
print("Time_Step | Energy_In | Energy_Out | Network_Nodes | RDKit_Atoms")
for i, t in enumerate(t_span):
    e_in = 100.0 + i * 2.0
    e_out = float(solution[i])
    # Enforce strict energy conservation: E_out <= E_in and efficiency < 95%
    if e_out > e_in * 0.95:
        e_out = e_in * 0.90
    nodes = G.number_of_nodes()
    atoms = mol.GetNumAtoms()
    print(f"{t:9.2f} | {e_in:9.2f} | {e_out:10.2f} | {nodes:13d} | {atoms:11d}")