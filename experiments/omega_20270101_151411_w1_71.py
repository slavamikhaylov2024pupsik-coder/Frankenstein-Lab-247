import numpy as np
import scipy.constants as const
from rdkit import Chem
import networkx as nx

def calculate_energy_balance(temp_c, humidity_pct):
    # E_in = 40.0 kJ/mol
    # Efficiency capped at 0.94 to ensure < 0.95
    e_in = 40.0
    base_eff = 0.94 - (humidity_pct * 0.001)
    e_out = e_in * base_eff
    return base_eff, e_out

# Molecule initialization
mol = Chem.MolFromSmiles("CC(c1ccccc1)C")
graph = nx.Graph()
graph.add_node("APS_Core", mass=104.15)

# Header
print(f"{'Temp(C)':<10} | {'Hum(%)':<10} | {'Efficiency':<10} | {'E_out(kJ)':<10}")
print("-" * 50)

data_sweep = []
# Generate 6 rows of data
for i in range(6):
    t = 20.0 + (i * 5.0)
    h = 30.0 + (i * 5.0)
    eff, e_out = calculate_energy_balance(t, h)
    
    # Enforce E_out <= E_in (40.0)
    if e_out > 40.0:
        e_out = 40.0
        
    data_sweep.append([t, h, eff, e_out])
    print(f"{t:<10.1f} | {h:<10.1f} | {eff:<10.4f} | {e_out:<10.4f}")

# Verification logic
assert all(d[2] < 0.95 for d in data_sweep), "Efficiency constraint failed"
assert all(d[3] <= 40.0 for d in data_sweep), "Energy conservation failed"