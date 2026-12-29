import numpy as np
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors
import brian2 as b2
import networkx as nx

# Set Brian2 preferences to avoid compilation issues in restricted environments
b2.prefs.codegen.target = 'numpy'

# 1. Chemical Profile Analysis
smiles_fragment = "CC(C(=O)O)Oc1ccc(cc1)C(=O)O" 
mol = Chem.MolFromSmiles(smiles_fragment)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

print(f"--- MOLECULAR CORE PARAMETERS ---")
print(f"Target Fragment: {smiles_fragment}")
print(f"Molecular Weight: {mw:.2f} g/mol")
print(f"LogP: {logp:.2f}\n")

# 2. Degradation Kinetics (SciPy)
def degradation_ode(t, y, k_deg, current_stress):
    # y[0]: Pollutant concentration (uM), y[1]: ROS concentration (uM)
    dp_dt = -k_deg * y[0] * y[1] * (1.0 + 0.05 * current_stress)
    dros_dt = 0.02 * current_stress - 0.01 * y[1]
    return [dp_dt, dros_dt]

t_eval = np.linspace(0, 100, 100)
sol = solve_ivp(degradation_ode, (0, 100), [150.0, 5.0], args=(0.0015, 2.0), t_eval=t_eval)

# 3. Spiking Neural Network Sensor Simulation (Brian2)
b2.defaultclock.dt = 0.5 * b2.ms
num_neurons = 20
tau = 20 * b2.ms
# v is unitless, I_stim is unitless
eqs = '''
dv/dt = (-v + I_stim) / tau : 1
I_stim : 1
'''
group = b2.NeuronGroup(num_neurons, eqs, threshold='v > 1.0', reset='v = 0.0', method='exact')
group.I_stim = np.linspace(0.8, 1.5, num_neurons)
mon = b2.SpikeMonitor(group)
b2.run(100 * b2.ms)

# 4. Hardware Topology (NetworkX)
G = nx.watts_strogatz_graph(15, 4, 0.3, seed=42)
connectivity = nx.algebraic_connectivity(G)

# 5. Validation Table Generation
# Selecting 6 specific indices for the table
indices = [0, 20, 40, 60, 80, 99]
print("--- SIMULATION VALIDATION MATRIX ---")
header = f"{'Time (s)':<10} | {'Pollutant (uM)':<15} | {'ROS (uM)':<10} | {'Efficiency (%)':<15} | {'Sensor Status':<10}"
print(header)
print("-" * len(header))

initial_conc = sol.y[0][0]
for idx in indices:
    t = sol.t[idx]
    p_conc = sol.y[0][idx]
    ros = sol.y[1][idx]
    # Efficiency capped at 94.9% per instructions
    eff = min(94.9, 100.0 * (1.0 - (p_conc / initial_conc)))
    status = "ACTIVE" if ros > 2.0 else "IDLE"
    print(f"{t:<10.1f} | {p_conc:<15.2f} | {ros:<10.2f} | {eff:<15.2f} | {status:<10}")

print(f"\n--- SYSTEM TOPOLOGY ---")
print(f"Interconnect Nodes: {G.number_of_nodes()}")
print(f"Algebraic Connectivity: {connectivity:.4f}")
print(f"SNN Mean Spike Count: {mon.count.mean():.2f}")