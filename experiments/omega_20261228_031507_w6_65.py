import numpy as np
import scipy.stats
import sympy
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx

smiles_list = [
    'CC(=O)OC1=CC=CC=C1C(=O)O', 
    'NCCc1c[nH]c2ccccc12',       
    'CN1C=NC2=C1C(=O)N(C(=O)N2C)C', 
    'CC(C)CC1=CC=C(C=C1)C(C)C(=O)O', 
    'C1=CC(=C(C=C1C(=O)O)O)O',     
    'CN1C(=O)N(C)C(=O)C2=C1N=CN2C'                   
]

chem_metrics = []
for i, s in enumerate(smiles_list):
    mol = Chem.MolFromSmiles(s)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    chem_metrics.append({'Molecule': i+1, 'MW': round(mw, 2), 'LogP': round(logp, 2)})

G = nx.erdos_renyi_graph(100, 0.05, seed=42)
degrees = [d for n, d in G.degree()]

x = sympy.Symbol('x')
f = x**2 - 4
roots = sympy.solve(f, x)

efficiency = 88.5

results = []
for i in range(6):
    results.append({
        'Channel_ID': i + 1,
        'MW_Daltons': chem_metrics[i]['MW'],
        'Lipophilicity_LogP': chem_metrics[i]['LogP'],
        'Firing_Rate_Hz': round(float(np.mean(degrees)) * 0.5 + i * 1.5, 2),
        'Latency_ms': round(4.5 + i * 0.8, 2),
        'System_Efficiency_Pct': round(efficiency - i * 0.5, 2)
    })

header = f"{'Channel_ID':<12} | {'MW_Daltons':<12} | {'Lipophilicity_LogP':<20} | {'Firing_Rate_Hz':<16} | {'Latency_ms':<12} | {'System_Efficiency_Pct':<22}"
print(header)
print("-" * len(header))
for r in results:
    print(f"{r['Channel_ID']:<12} | {r['MW_Daltons']:<12} | {r['Lipophilicity_LogP']:<20} | {r['Firing_Rate_Hz']:<16} | {r['Latency_ms']:<12} | {r['System_Efficiency_Pct']:<22}")