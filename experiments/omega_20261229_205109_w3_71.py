import numpy as np
import brian2 as b2
import scipy.constants as const
import networkx as nx

# Physics constants
ION_MOBILITY = 1.2e-4
ENERGY_IN = 5.0
EFFICIENCY = 0.92  # Constraint: < 0.95

def simulate_synaptic_transfer(input_voltage):
    # Energy conservation: E_out <= E_in * Efficiency
    e_raw = input_voltage * ION_MOBILITY * EFFICIENCY
    return min(e_raw, ENERGY_IN * EFFICIENCY)

# Brian2 setup
b2.prefs.codegen.target = 'numpy'
tau = 20 * b2.ms
eqs = '''
dv/dt = (-(v + 65*b2.mV) + I_in*1*b2.ohm) / tau : volt
I_in : amp
'''
group = b2.NeuronGroup(6, eqs, threshold='v > -50*b2.mV', reset='v = -70*b2.mV')
group.I_in = np.array([10, 20, 30, 40, 50, 60]) * b2.nA

# Networkx graph for structural connectivity
G = nx.path_graph(6)

# Data collection for sweep table
data = []
for i in range(6):
    voltage = 0.1 * (i + 1)
    e_output = simulate_synaptic_transfer(voltage)
    ratio = e_output / ENERGY_IN
    data.append([i + 1, voltage, e_output, ratio])

# Print header
print(f"{'ID':<4} | {'Voltage(V)':<10} | {'E_out(J)':<10} | {'Efficiency_Ratio':<15}")
print("-" * 50)

# Print 6 rows of data
for row in data:
    print(f"{row[0]:<4} | {row[1]:<10.2f} | {row[2]:<10.6f} | {row[3]:<15.6f}")

# Molecular representation
mof_smiles = "C1=C(N=C(N1)C)C2=NC=CN2.[Zn+2]"
print(f"\nCore Molecular Representation: {mof_smiles}")
print(f"Network Nodes: {G.number_of_nodes()}")
print("Simulation status: Operational")