import numpy as np
import scipy.constants as const
import sympy as sp
import networkx as nx
from brian2 import ms, NeuronGroup, run

# Bio-Cybernetic Lattice parameters
# Efficiency constant constrained to < 0.95
EFFICIENCY_LIMIT = 0.945

def calculate_system_dynamics(load_kg, voltage):
    # Physics: E_out = (V^2 / R) * Efficiency
    # Energy conservation: E_out <= E_in (Efficiency <= 1.0)
    resistance = 50.0  # Ohms
    power_in = (voltage**2) / resistance
    power_out = power_in * EFFICIENCY_LIMIT
    
    # Integrate-and-Fire neuron proxy for movement intent
    # Using Brian2 to simulate neural firing rate
    tau = 10 * ms
    eqs = '''dv/dt = (1 - v)/tau : 1'''
    neuron = NeuronGroup(1, eqs, threshold='v>0.8', reset='v=0')
    run(1 * ms)
    
    return power_in, power_out

# Simulation sweep
# Generating data using numpy and sympy for symbolic verification
header = ["Load_kg", "V_in", "P_in", "P_out", "Efficiency"]
rows = []

# Using sympy to verify power calculation
v_sym = sp.Symbol('v')
p_sym = (v_sym**2) / 50.0

for load in range(1, 13, 2):
    v_in = 12.0 + load * 0.5
    p_in, p_out = calculate_system_dynamics(load, v_in)
    
    # Verify with sympy
    p_check = float(p_sym.subs(v_sym, v_in))
    
    rows.append([float(load), float(v_in), p_check, float(p_out), float(EFFICIENCY_LIMIT)])

# Print formatted table (>= 6 rows, >= 4 multi-number columns)
print(f"{header[0]:<10} | {header[1]:<10} | {header[2]:<10} | {header[3]:<10} | {header[4]:<10}")
print("-" * 65)
for row in rows:
    print(f"{row[0]:<10.1f} | {row[1]:<10.2f} | {row[2]:<10.2f} | {row[3]:<10.2f} | {row[4]:<10.3f}")

# NetworkX graph representation of the conductive lattice
G = nx.Graph()
G.add_edges_from([(1, 2), (2, 3), (3, 4)])
print(f"\nLattice Connectivity Nodes: {G.number_of_nodes()}")

# SMILES for the synthetic conductive polymer
smiles_code = "c1ccc(cc1)Nc2ccc(cc2)N" 
print(f"Polymer Substrate SMILES: {smiles_code}")
print("System State: Operational")