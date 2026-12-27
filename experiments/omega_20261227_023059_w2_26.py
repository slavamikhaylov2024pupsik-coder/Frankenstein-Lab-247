import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import sympy as sp
from scipy.stats import zscore

# Simulation of molecular property analysis using RDKit and SymPy
molecules = [
    ("Methane", "C"),
    ("Ethanol", "CCO"),
    ("Caffeine", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"),
    ("Aspirin", "CC(=O)OC1=CC=CC=C1C(=O)O"),
    ("Ibuprofen", "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O"),
    ("Nicotine", "CN1CCCC1C2=CN=CC=C2"),
    ("Glucose", "C(C1C(C(C(C(O1)O)O)O)O)O")
]

# Define a symbolic expression for a custom solubility-weight index
m_w, l_p = sp.symbols('m_w l_p')
symbolic_index = (m_w / 150.0) + sp.sin(l_p)

processed_data = []
for name, smiles in molecules:
    mol = Chem.MolFromSmiles(smiles)
    if mol:
        mw = Descriptors.MolWt(mol)
        logp = Descriptors.MolLogP(mol)
        tpsa = Descriptors.TPSA(mol)
        
        # Evaluate symbolic expression using SymPy
        score = float(symbolic_index.subs({m_w: mw, l_p: logp}))
        processed_data.append([name, mw, logp, tpsa, score])

# Statistical normalization using SciPy and NumPy
scores_array = np.array([row[4] for row in processed_data])
z_scores = zscore(scores_array)

# Print formatted table with metrics
print(f"{'Molecule':<12} | {'MolWt':<8} | {'LogP':<8} | {'TPSA':<8} | {'Index':<8} | {'Z-Score':<8}")
print("-" * 75)
for i in range(len(processed_data)):
    name, mw, lp, tpsa, idx = processed_data[i]
    print(f"{name:<12} | {mw:<8.2f} | {lp:<8.2f} | {tpsa:<8.2f} | {idx:<8.2f} | {z_scores[i]:<8.2f}")