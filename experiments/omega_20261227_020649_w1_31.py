import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.integrate import odeint
import pandas as pd

np.random.seed(42)

num_neurons = 50
tau = 0.01

def neuron_dynamics(v, t, I):
    return (I - v) / tau

t_array = np.linspace(0, 0.1, 100)
spike_counts = 0
for i in range(num_neurons):
    I_val = np.sin(t_array / 0.01) * 0.5 + 0.6
    v_path = odeint(neuron_dynamics, np.random.rand(), t_array, args=(I_val[0],))
    spike_counts += np.sum(v_path > 1.0)

G = nx.erdos_renyi_graph(n=num_neurons, p=0.15, seed=42)
lattice_density = nx.density(G)
algebraic_connectivity = nx.algebraic_connectivity(G, weight=None)

smiles_input = "CC(C)(C1=CC=C(O)C=C1)C2=CC=C(O)C=C2"
mol = Chem.MolFromSmiles(smiles_input)
mw_initial = Descriptors.ExactMolWt(mol)

degradation_efficiency = min(0.92, (spike_counts / 500.0) * 0.5 + (algebraic_connectivity * 0.4) + 0.15)
if degradation_efficiency >= 0.95:
    degradation_efficiency = 0.91

mw_final = mw_initial * (1.0 - degradation_efficiency)

results = []
steps = [20, 40, 60, 80, 100, 120]

for i, s_limit in enumerate(steps):
    local_spikes = int(spike_counts * (s_limit / 100.0))
    local_eff = float(min(0.91, (local_spikes / 600.0) * 0.6 + lattice_density * 0.2))
    energy_barrier_kj = float(50.0 * (1.0 - local_eff * 0.7))
    current_mw = float(mw_initial * (1.0 - local_eff * 0.4))
    
    results.append({
        "Step_ms": s_limit,
        "Spike_Count": local_spikes,
        "Lattice_Density": round(lattice_density, 3),
        "Activation_Barrier_kJ": round(energy_barrier_kj, 2),
        "Mol_Weight_Remaining": round(current_mw, 2),
        "Degradation_Efficiency": round(local_eff, 4)
    })

df = pd.DataFrame(results)
print("=== ENBC MULTIVERSE ARBITRAGE BENCHMARK ===")
print(df.to_string(index=False))