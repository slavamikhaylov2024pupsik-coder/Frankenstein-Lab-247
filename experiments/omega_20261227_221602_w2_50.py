import numpy as np
from scipy.stats import norm
import sympy as sp
import networkx as g
from rdkit import Chem
from rdkit.Chem import Descriptors

smiles_core = "c1cc2nc(ccc2cc1)C3=CC=CC=C3"
mol = Chem.MolFromSmiles(smiles_core)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

np.random.seed(42)
N_neurons = 1000
v = np.zeros(N_neurons)
tau = 0.01
dt = 0.0001
t_steps = int(0.05 / dt)

sot_currents = np.random.normal(loc=1.2, scale=0.3, size=N_neurons)
for _ in range(t_steps):
    v += (-v + sot_currents) * (dt / tau)

current_densities = np.linspace(1e6, 1e7, 10)
switching_probabilities = 1.0 / (1.0 + np.exp(-(current_densities - 5e6) / 1e6))
efficiency_metric = (1.0 - np.abs(switching_probabilities - 0.5)) * 90.0

data = {
    'J_SOT (A/cm^2)': current_densities,
    'Switching_Prob': switching_probabilities,
    'Core_MW': [mw] * 10,
    'Core_LogP': [logp] * 10,
    'Device_Efficiency (%)': efficiency_metric
}

headers = list(data.keys())
rows = list(zip(*(data[h] for h in headers)))

header_str = " | ".join(f"{h:<22}" for h in headers)
sep_str = "-" * len(header_str)

print(header_str)
print(sep_str)
for row in rows:
    row_str = " | ".join(f"{val:<22.4f}" if isinstance(val, float) else f"{str(val):<22}" for val in row)
    print(row_str)