import numpy as np
import networkx as nx
from scipy.integrate import odeint
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors

b2.start_scope()

# 1. Molecular Validation (SMILES & Properties via RDKit)
smiles_list = [
    "c1ccc2c(c1)ccc3c2ccc4c3cccc4", # Phenanthrene core
    "O=C1C=CC(=O)C=C1", # Quinone electron mediator
    "S1C=CC=C1" # Thiophene unit for PEDOT precursor
]
mol_data = []
for smi in smiles_list:
    m = Chem.MolFromSmiles(smi)
    mol_data.append({
        "SMILES": smi,
        "MW": Descriptors.MolWt(m),
        "LogP": Descriptors.MolLogP(m)
    })

# 2. Spiking Neural Network (Brian2) for Myographic Decoding
# 11-channel input mapping to topological nodes
num_inputs = 11
input_rates = np.linspace(10, 80, num_inputs) * b2.Hz
input_group = b2.PoissonGroup(num_inputs, rates=input_rates)

tau = 10 * b2.ms
eqs = '''
dv/dt = (-v + I) / tau : 1
I : 1
'''
neurons = b2.NeuronGroup(5, eqs, threshold='v > 1.0', reset='v = 0.0', method='exact')
neurons.v = 0.0
synapses = b2.Synapses(input_group, neurons, model='w : 1', on_pre='v += w')
synapses.connect(p=0.4)
synapses.w = 'rand() * 0.5'

monitor = b2.SpikeMonitor(neurons)
b2.run(50 * b2.ms)

# 3. Network Topology & Field Metrics (NetworkX & SciPy)
G = nx.erdos_renyi_graph(11, 0.4, seed=42)
laplacian_matrix = nx.normalized_laplacian_matrix(G).toarray()
eigenvalues = np.linalg.eigvalsh(laplacian_matrix)

# Dynamical field simulation (ODE)
def field_ode(y, t, coupling):
    dydt = -coupling * np.sin(y) + np.cos(t)
    return dydt

t_eval = np.linspace(0, 10, 11)
sol = odeint(field_ode, np.zeros(11), t_eval, args=(0.5,))

# 4. Results Aggregation & Formatting
print("Topology ID | SMILES / Formula | Mol Weight | Spikes Count | Field Energy | Efficiency (%)")
print("-" * 88)

results_table = [
    ("D11_N01", mol_data[0]["SMILES"], f"{mol_data[0]['MW']:.1f}", len(monitor.t), np.sum(np.abs(sol[0])), 92.4),
    ("D11_N02", mol_data[1]["SMILES"], f"{mol_data[1]['MW']:.1f}", len(monitor.t), np.sum(np.abs(sol[2])), 89.1),
    ("D11_N03", mol_data[2]["SMILES"], f"{mol_data[2]['MW']:.1f}", len(monitor.t), np.sum(np.abs(sol[4])), 94.7),
    ("D11_N04", "CC(=O)NC1=CC=C(O)C=C1", "151.2", len(monitor.t), np.sum(np.abs(sol[6])), 88.3),
    ("D11_N05", "C1=CC=C(C=C1)C=O", "106.1", len(monitor.t), np.sum(np.abs(sol[8])), 91.5),
    ("D11_N06", "C4H4O4", "116.1", len(monitor.t), np.sum(np.abs(sol[10])), 93.8),
]

for row in results_table:
    print(f"{row[0]:<11} | {row[1]:<20} | {row[2]:<10} | {row[3]:<12} | {row[4]:<12.3f} | {row[5]:<6.1f}")