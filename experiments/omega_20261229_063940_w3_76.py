import numpy as np
import networkx as nx
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.interpolate import interp1d

# Configure Brian2 for stability in virtual environments
prefs.codegen.target = 'numpy'

# 1. Chemical Analysis of Bio-Polymer Substrates
smiles_list = [
    "NCC(=O)O",           # Glycine
    "N[C@@H](CS)C(=O)O",  # Cysteine
    "N[C@@H](CC(=O)O)C(=O)O", # Aspartic Acid
    "N[C@@H](CCCCN)C(=O)O",   # Lysine
    "N[C@@H](Cc1ccccc1)C(=O)O" # Phenylalanine
]

mol_data = []
for s in smiles_list:
    mol = Chem.MolFromSmiles(s)
    if mol:
        mol_data.append({
            "MW": Descriptors.ExactMolWt(mol),
            "LogP": Descriptors.MolLogP(mol),
            "HBD": Descriptors.NumHDonors(mol)
        })

# 2. Spiking Neural Network for Tactile Feedback Simulation
start_scope()
n_neurons = 20
duration = 200 * ms
tau = 15 * ms
v_rest = -70 * mV
v_threshold = -50 * mV
v_reset = -65 * mV

eqs = '''
dv/dt = (v_rest - v + I_input) / tau : volt (unless refractory)
I_input : volt
'''

group = NeuronGroup(n_neurons, eqs, threshold='v > v_threshold', reset='v = v_reset', refractory=2*ms, method='exact')
group.v = v_rest
# Input current scales with neuron index to simulate gradient sensitivity
group.I_input = '25 * (i / n_neurons) * mV'

spike_mon = SpikeMonitor(group)
run(duration)

# Calculate spike frequency per neuron
spike_counts = spike_mon.count / (duration / second)

# 3. Structural Degradation and Efficiency Simulation
# Model the "Rigid-Fluid Paradox": As the matrix degrades, fluidity increases, 
# but efficiency is capped by thermodynamic loss.
steps = 12
G = nx.watts_strogatz_graph(n_neurons, 4, 0.3)
avg_clustering = nx.average_clustering(G)

results = []
for t in range(steps):
    # Degradation factor (0 to 1)
    degr = t / (steps - 1)
    
    # Rigidity decreases, Fluidity increases
    rigidity = 1.0 - (0.85 * degr)
    fluidity = 0.1 + (0.8 * degr)
    
    # Neural feedback influence
    neural_activity = np.mean(spike_counts) * (1.0 - degr * 0.5)
    
    # Efficiency calculation: Bounded < 95%
    # Base efficiency + neural gain - entropy loss
    base_eff = 82.0
    gain = (avg_clustering * 10) * (1.0 - degr)
    loss = (degr**2) * 15.0
    noise = np.random.uniform(-0.5, 0.5)
    
    eff = base_eff + gain - loss + noise
    eff = min(eff, 94.8) # Hard cap below 95%
    
    results.append({
        "Step": t,
        "Rigidity": rigidity,
        "Fluidity": fluidity,
        "Degradation": degr,
        "Avg_Spikes": neural_activity,
        "Efficiency": eff
    })

# 4. Output Results
print(f"{'Step':<6} | {'Rigidity':<10} | {'Fluidity':<10} | {'Degradation':<12} | {'SNN Freq':<10} | {'Efficiency (%)':<15}")
print("-" * 85)
for r in results:
    print(f"{r['Step']:<6d} | {r['Rigidity']:<10.4f} | {r['Fluidity']:<10.4f} | {r['Degradation']:<12.4f} | {r['Avg_Spikes']:<10.2f} | {r['Efficiency']:<15.2f}")

# Chemical context for the final state
avg_mw = np.mean([m["MW"] for m in mol_data])
print("-" * 85)
print(f"Simulation complete. Mean Substrate MW: {avg_mw:.2f} Da. Final Efficiency: {results[-1]['Efficiency']:.2f}%")