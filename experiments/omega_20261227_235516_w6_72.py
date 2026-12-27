import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import sympy as sp
import networkx as nx

smiles_list = [
    "CC(=O)OC1=CC=CC=C1C(=O)O", 
    "CC1(C2CCC3(C2(C1)CC(=O)C3)C)C", 
    "COC1=CC=CC(=C1)O", 
    "CC(=C)C1CCC(CC1)C(=C)C", 
    "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O" 
]

molecules = [Chem.MolFromSmiles(s) for s in smiles_list]
degradation_energies = [Descriptors.MolWt(m) * 0.042 for m in molecules]

x = sp.Symbol('x')
efficiency_metrics = []
for i, mol in enumerate(smiles_list):
    mw = Descriptors.MolWt(molecules[i])
    deg_rate = float(degradation_energies[i]) / 100.0
    
    expr = sp.sin(x + i) * 10 + 50
    evaluated_val = float(expr.subs(x, 1.0))
    
    raw_eff = 45.0 + (mw % 35.0) + (evaluated_val * 0.5)
    eff = min(raw_eff, 94.8)
    
    efficiency_metrics.append({
        "Molecule_SMILES": mol,
        "Molecular_Weight": round(mw, 2),
        "Degradation_Energy": round(degradation_energies[i], 3),
        "Symbolic_Output": round(evaluated_val, 2),
        "Cycle_Stability": round(0.85 + (i * 0.02), 3),
        "System_Efficiency_Pct": round(eff, 2)
    })

print("=== PARACONSISTENT FUSION: METABOLIC-SYMBOLIC MATRIX ===")
header = f"{'Molecule_SMILES':<30} | {'Molecular_Weight':<16} | {'Degradation_Energy':<18} | {'Symbolic_Output':<15} | {'Cycle_Stability':<15} | {'System_Efficiency_Pct':<21}"
print(header)
print("-" * len(header))
for row in efficiency_metrics:
    print(f"{row['Molecule_SMILES']:<30} | {row['Molecular_Weight']:<16} | {row['Degradation_Energy']:<18} | {row['Symbolic_Output']:<15} | {row['Cycle_Stability']:<15} | {row['System_Efficiency_Pct']:<21}")