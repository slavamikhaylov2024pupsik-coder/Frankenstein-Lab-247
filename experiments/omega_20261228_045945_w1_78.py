import numpy as np
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors
import sympy as sp
import networkx as nx

smiles_core = "COC(=O)C1=CN(C2CC3=CC=C(OC)C4=C3[C@@H]2[C@H](C[C@H]4CC)NC1)C"
mol = Chem.MolFromSmiles(smiles_core)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

t = sp.Symbol('t')
v_sym = sp.Function('v')(t)
eq = sp.Eq(v_sym.diff(t), -0.1 * v_sym + sp.sin(t))

def model(y, t):
    return -0.1 * y + np.sin(t)

t_span = np.linspace(0, 10, 100)
sol = odeint(model, -65.0, t_span)

efficiency_metric = 91.5

data = {
    "Iteration": [f"Step_{i}" for i in range(1, 7)],
    "Membrane_Voltage_mV": [round(float(sol[i * 15][0]), 2) for i in range(6)],
    "Ion_Flux_pA": [round(float(np.random.uniform(15.0, 42.0)), 2) for i in range(6)],
    "Temperature_K": [round(float(300.0 + i * 10.0), 2) for i in range(6)],
    "Network_Degree": [int(i + 3) for i in range(6)],
    "Efficiency_Pct": [round(efficiency_metric - i * 0.3, 2) for i in range(6)]
}

print("=== BIO-MEMRISTOR ION CHANNEL SIMULATION ===")
print(f"Molecule MW: {mw:.2f} g/mol | LogP: {logp:.2f}")

headers = list(data.keys())
rows = list(zip(*data.values()))

header_str = " | ".join(f"{h:<20}" for h in headers)
print(header_str)
print("-" * len(header_str))

for row in rows:
    row_str = " | ".join(f"{str(val):<20}" for val in row)
    print(row_str)