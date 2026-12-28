import numpy as np
from scipy.optimize import minimize
import sympy as sp
import networkx as nx
import pandas as pd

def sevenfold_rotation_matrix(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

def calculate_system_efficiency(n_neurons, myelin_drift):
    base_eff = 0.94
    penalty = (myelin_drift * 0.15) / (1 + n_neurons * 0.001)
    return max(0.65, base_eff - penalty)

data = []
for i in range(6):
    drift = 0.1 + (i * 0.15)
    eff = calculate_system_efficiency(1024, drift)
    data.append([i+1, 1024, round(drift, 2), round(eff * 100, 2), "Active", "Stable"])

df = pd.DataFrame(data, columns=["Stage", "Neuron_Count", "Domain_Shift_Index", "Efficiency_Pct", "Calibration", "Status"])
print(df.to_string(index=False))

smiles = "CC(=O)NC(CC(=O)O)C(=O)O"
print(f"\nStabilizing Molecule SMILES: {smiles}")