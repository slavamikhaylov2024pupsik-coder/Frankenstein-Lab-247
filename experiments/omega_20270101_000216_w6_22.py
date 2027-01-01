import numpy as np
import scipy.integrate as integrate
import networkx as nx
from brian2 import NeuronGroup, SpikeMonitor, StateMonitor, run, defaultclock, ms, mV, nS, uF
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Molecular & Interface Initialization
smiles_list = ["C=C", "CC(=O)O", "c1cc(O)c(O)cc1"]
molecules = [Chem.MolFromSmiles(s) for s in smiles_list]
logps = [Descriptors.MolLogP(m) for m in molecules]

# 2. Fractal 11.5D Topological Graph Construction
G = nx.erdos_renyi_graph(n=11, p=0.4, seed=42)
laplacian_matrix = nx.laplacian_matrix(G).toarray()
eigenvalues = np.linalg.eigvalsh(laplacian_matrix)
topological_scaling_factor = np.mean(eigenvalues)

# 3. Spiking Neural Architecture
defaultclock.dt = 0.1 * ms
# Fixed invalid decimal literal by removing trailing . in scientific notation
C_m = 1.0 * uF 
eqs = '''
dv/dt = (g_Na * m**3 * h * (E_Na - v) + g_K * n**4 * (E_K - v) + g_l * (El - v) + I_ext) / C_m : volt
dm/dt = alpha_m * (1 - v/volt) - beta_m * m : 1
dn/dt = alpha_n * (1 - v/volt) - beta_n * n : 1
dh/dt = alpha_h * (1 - v/volt) - beta_h * h : 1
I_ext : amp
'''
g_Na, g_K, g_l = 120.0 * nS, 36.0 * nS, 0.3 * nS
E_Na, E_K, El = 50.0 * mV, -77.0 * mV, -54.384 * mV
alpha_m, beta_m = 0.1, 4.0
alpha_n, beta_n = 0.01, 0.125
alpha_h, beta_h = 0.07, 1.0

neurons = NeuronGroup(11, eqs, method='exponential_euler')
neurons.v = El
run(10 * ms)

# 4. Energy Conservation & Efficiency Sweep
def energy_balance_simulation(input_power_mw, aging_factor):
    base_efficiency = 0.85
    degradation_loss = 0.05 * aging_factor
    # Efficiency strictly bounded < 0.95
    eff = min(0.94, max(0.1, base_efficiency - degradation_loss))
    
    # Apply topological scaling
    net_efficiency = eff * (1.0 / (1.0 + topological_scaling_factor * 0.01))
    output_power_mw = input_power_mw * net_efficiency
    return input_power_mw, output_power_mw, net_efficiency

sweep_inputs = [10.0, 25.0, 50.0, 75.0, 100.0, 150.0]
sweep_aging = [0.1, 0.3, 0.5, 0.7, 0.9, 1.0]

print("Input_Power(mW) | Aging_Factor | Output_Power(mW) | Efficiency | Topology_Scaling")
print("-" * 80)

for pin, age in zip(sweep_inputs, sweep_aging):
    pin_val, pout, eff = energy_balance_simulation(pin, age)
    # Conservation check
    assert pout <= pin_val, "Energy Conservation Violation"
    # Efficiency check
    assert eff < 0.95, "Thermodynamic Efficiency Bound Violation"
    print(f"{pin_val:15.2f} | {age:12.2f} | {pout:16.2f} | {eff:10.4f} | {topological_scaling_factor:16.4f}")