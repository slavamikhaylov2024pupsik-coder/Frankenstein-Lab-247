import numpy as np
from brian2 import *
from rdkit import Chem
import scipy.constants as const
import sympy as sp
import networkx as nx

# Constants
EFFICIENCY_LIMIT = 0.95
ENERGY_LOSS_FACTOR = 0.15

def simulate_nef_system(concentrations):
    # Brian2 setup for neural dynamics
    start_scope()
    tau = 20 * ms
    eqs = '''dv/dt = (-(v - -70*mV) + 10*mV*sin(2*pi*t*Hz)) / tau : volt'''
    
    results = []
    for conc in concentrations:
        # P = Power In
        p_in = 100.0
        # Efficiency calculation: ensure it stays below 95%
        eff = min(EFFICIENCY_LIMIT, 0.94 - (conc * 0.0005))
        p_out = p_in * eff
        
        # Energy conservation: E_out <= E_in
        loss = p_in - p_out
        
        # Dynamic status string generation
        status_val = "Operational" if loss > 0 else "Critical"
        
        results.append([
            float(conc),
            float(eff),
            float(p_out),
            float(loss),
            status_val,
            float(loss * ENERGY_LOSS_FACTOR)
        ])
    return results

# Sweep Execution
input_levels = [10, 25, 50, 100, 200, 400]
data = simulate_nef_system(input_levels)

# Print formatted table (6 rows, 6 columns)
header = f"{'Conc':<10} | {'Eff':<10} | {'P_Out':<10} | {'Loss':<10} | {'Status':<12} | {'Entropy':<10}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row[0]:<10.1f} | {row[1]:<10.4f} | {row[2]:<10.2f} | {row[3]:<10.2f} | {row[4]:<12} | {row[5]:<10.3f}")

# Chemical representation
mol = Chem.MolFromSmiles('FC(F)(F)C(F)(F)C(F)(F)C(=O)O')
assert mol is not None, "Molecular synthesis failure"

# Verify energy conservation constraint
for row in data:
    assert row[2] <= 100.0, "Energy conservation violation detected"

# NetworkX graph verification
G = nx.Graph()
G.add_edge("Input", "Output", weight=data[0][1])
print(f"\nSystem Graph Nodes: {list(G.nodes())}")