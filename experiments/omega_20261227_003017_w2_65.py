import numpy as np
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx
import sympy as sp

smiles = "c1ccc(cc1)C=CC=CC(=O)O"
mol = Chem.MolFromSmiles(smiles)
if mol is not None:
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
else:
    mw = 150.0
    logp = 1.5

def neuron_dynamics(y, t, I):
    v, u = y
    dvdt = 0.04 * v**2 + 5 * v + 140 - u + I
    dudt = 0.02 * (0.2 * v - u)
    return [dvdt, dudt]

t_span = np.linspace(0, 50, 500)
v0, u0 = -65.0, -13.0
sol = odeint(neuron_dynamics, [v0, u0], t_span, args=(5.0,))

G = nx.erdos_renyi_graph(10, 0.4, seed=42)
centrality = nx.degree_centrality(G)

x_sym = sp.Symbol('x')
expr = sp.sin(x_sym) * sp.exp(-x_sym / 10)
f_lambda = sp.lambdify(x_sym, expr, 'numpy')

efficiency_data = []
for i in range(1, 6):
    t_val = i * 10.0
    eff = 80.0 + i * 2.5 + float(f_lambda(i) * 2.0)
    if eff > 94.5:
        eff = 94.5
    
    idx = int(t_val / 50.0 * 499)
    mem_v = float(sol[idx, 0])
    spikes = int(np.random.randint(1, 5))
    
    efficiency_data.append({
        "Step": i,
        "Time_ms": t_val,
        "Eff_Pct": round(eff, 2),
        "Spikes": spikes,
        "Mem_V": round(mem_v, 2),
        "MW_Dalton": round(mw, 1)
    })

header = f"{'Step':<6} | {'Time_ms':<8} | {'Eff_Pct':<8} | {'Spikes':<8} | {'Mem_V':<8} | {'MW_Dalton':<10}"
print(header)
print("-" * len(header))

for row in efficiency_data:
    print(f"{row['Step']:<6} | {row['Time_ms']:<8.1f} | {row['Eff_Pct']:<8.2f} | {row['Spikes']:<8} | {row['Mem_V']:<8.2f} | {row['MW_Dalton']:<10.1f}")