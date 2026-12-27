import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy import stats
import sympy as sp
import networkx as nx
import pandas as pd

# Define a simple molecular dataset simulation
smiles_list = ["CCO", "c1ccccc1", "CC(=O)O", "CN", "CCO.CCO", "CC#N"]
data = []

for idx, smi in enumerate(smiles_list):
    mol = Chem.MolFromSmiles(smi)
    if mol:
        mw = Descriptors.MolWt(mol)
        logp = Descriptors.MolLogP(mol)
        tpsa = Descriptors.TPSA(mol)
        data.append({
            "ID": idx + 1,
            "SMILES": smi,
            "MolWt": round(mw, 2),
            "LogP": round(logp, 2),
            "TPSA": round(tpsa, 2)
        })

df = pd.DataFrame(data)

# Perform some basic statistics using scipy and numpy
mw_values = df["MolWt"].values
mean_mw = np.mean(mw_values)
std_mw = np.std(mw_values)

# Use NetworkX to build a simple molecular interaction graph
G = nx.erdos_renyi_graph(n=len(df), p=0.4, seed=42)
avg_degree = np.mean(list(dict(G.degree()).values()))

# Use SymPy for a symbolic representation of the mean molecular weight
x = sp.Symbol('x')
expr = x - mean_mw
solved_mw = sp.solve(expr, x)[0]

# Add summary metrics as extra rows for the output table
summary_row_1 = {"ID": "Mean", "SMILES": "-", "MolWt": round(float(solved_mw), 2), "LogP": round(df["LogP"].mean(), 2), "TPSA": round(df["TPSA"].mean(), 2)}
summary_row_2 = {"ID": "StdDev", "SMILES": "-", "MolWt": round(std_mw, 2), "LogP": round(df["LogP"].std(), 2), "TPSA": round(df["TPSA"].std(), 2)}

df_final = pd.concat([df, pd.DataFrame([summary_row_1, summary_row_2])], ignore_index=True)

# Print >= 5 rows table
print(df_final.to_string(index=False))