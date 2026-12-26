import numpy as np
from scipy import stats
import sympy as sp
from rdkit import Chem

# Define molecular scaffold: Doped LiNiPO4 variant
smiles_list = ['[Li+].[O-]P(=O)([O-])[Ni+2]', 'O=P([O-])([O-])[O-]', '[Li+].[O-]P(=O)([O-])[Co+2]', '[Li+].[O-]P(=O)([O-])[Mn+2]', '[Li+].[O-]P(=O)([O-])[Fe+2]']
molecules = [Chem.MolFromSmiles(s) for s in smiles_list]

data = []
for i, mol in enumerate(molecules):
    mw = Chem.Descriptors.ExactMolWt(mol) if mol else 0.0
    formula = Chem.rdMolDescriptors.CalcMolFormula(mol) if mol else "N/A"
    data.append((i+1, formula, round(mw, 2), "Stable" if mol else "Invalid"))

print(f"{'Index':<6}{'Formula':<15}{'MolWt':<10}{'Status':<10}")
print("-" * 41)
for row in data:
    print(f"{row[0]:<6}{row[1]:<15}{row[2]:<10}{row[3]:<10}")