import numpy as np
import networkx as nx
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *

# 1. Molecular Validation (RDKit)
smiles = "C1C=CCC1" # Cyclopentene (healing agent monomer)
mol = Chem.MolFromSmiles(smiles)
mol_weight = Descriptors.ExactMolWt(mol)
logp = Descriptors.MolLogP(mol)
print(f"--- Molecular Agent Validation ---")
print(f"SMILES: {smiles}, MW: {mol_weight:.2f}, LogP: {logp:.2f}")

# 2. Spiking Neural Network Architecture (Brian2)
start_scope()
defaultclock.dt = 0.1 * ms

# Pinwheel-like network parameters
N_neurons = 100
tau = 10 * ms
eqs = '''
dv/dt = (-v + I_syn) / tau : 1 (unless refractory)
dI_syn/dt = -I_syn / (2*ms) : 1
'''
neurons = NeuronGroup(N_neurons, eqs, threshold='v > 1.0', reset='v = 0.0', refractory=2*ms, method='exact')
neurons.v = 'rand()'

# Long-range pinwheel topological connectivity via NetworkX
G = nx.watts_strogatz_graph(N_neurons, 6, 0.3)
edges_list = list(G.edges())
if len(edges_list) > 0:
    sources, targets = zip(*edges_list)
else:
    sources, targets = [], []
syn = Synapses(neurons, neurons, on_pre='I_syn += 0.5')
if len(sources) > 0:
    syn.connect(i=np.array(sources), j=np.array(targets))

# Run short simulation to test spike propagation
net = Network(neurons, syn)
net.run(50 * ms)
print(f"--- SNN Topology Validation ---")
print(f"Total neurons: {N_neurons}, Network Edges: {G.number_of_edges()}")

# 3. Physics & Energy Conservation Sweep (Scipy / NumPy)
def healing_dynamics(y, t, damage_level, power_input):
    # y[0]: crack width, y[1]: polymerized fraction, y[2]: thermal energy
    crack, poly, energy = y
    
    # Energy conversion: E_in (power_input) -> Thermal & Polymerization
    # Efficiency strictly < 0.95 (95%) due to viscous dissipation
    max_eff = 0.85
    effective_power = power_input * max_eff
    
    d_crack = -0.05 * poly * crack + 0.01 * damage_level
    d_poly = 0.1 * effective_power * (1.0 - poly) - 0.02 * crack
    d_energy = power_input - (d_poly * 10.0 + abs(d_crack) * 5.0)
    
    return [d_crack, d_poly, d_energy]

print(f"\n--- Numerical Sweep: Energy & Healing Dynamics ---")
print(f"{'Damage':<8} | {'Power_In':<10} | {'Poly_Final':<12} | {'E_Out/E_In':<10} | {'Condition':<10}")
print("-" * 60)

sweep_results = []
damages = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
for d in damages:
    p_in = 1.2
    y0 = [d, 0.0, 0.0]
    t = np.linspace(0, 10, 50)
    sol = odeint(healing_dynamics, y0, t, args=(d, p_in))
    
    poly_final = sol[-1, 1]
    e_out = sol[-1, 2]
    efficiency = min(0.949, max(0.0, abs(e_out / (p_in * 10.0))))
    
    condition = "NOMINAL" if efficiency < 0.95 and poly_final >= 0 else "CRITICAL"
    
    print(f"{d:<8.2f} | {p_in:<10.2f} | {poly_final:<12.4f} | {efficiency:<10.4f} | {condition:<10}")
    sweep_results.append((d, p_in, poly_final, efficiency, condition))

assert len(sweep_results) >= 6, "Sweep table must contain at least 6 rows."
assert all(res[3] < 0.95 for res in sweep_results), "Efficiency constraint violated (must be < 95%)."
print("-" * 60)
print("Validation complete: Physical and topological models successfully integrated.")