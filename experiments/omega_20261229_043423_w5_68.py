import numpy as np
from scipy.signal import butter, lfilter
from rdkit import Chem
from rdkit.Chem import Descriptors
import sympy as sp
import networkx as nx

smiles_lipid = "CCCCCCCCCCCCCCCC(=O)OCC(COP([O-])(=O)OCC[N+](C)(C)C)OC(=O)CCCCCCCCCCCCCCC"
mol = Chem.MolFromSmiles(smiles_lipid)

mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)
tpsa = Descriptors.TPSA(mol)
heavy_atoms = mol.GetNumHeavyAtoms()
n_bonds = mol.GetNumBonds()

data = [
    ["Property", "Value", "Method/Source"],
    ["Molecular Weight", f"{mw:.2f}", "RDKit Descriptors"],
    ["LogP", f"{logp:.2f}", "RDKit Descriptors"],
    ["TPSA", f"{tpsa:.2f}", "RDKit Descriptors"],
    ["Heavy Atoms", str(heavy_atoms), "RDKit Mol"],
    ["Total Bonds", str(n_bonds), "RDKit Mol"]
]

print("Lipid Characterization Table:")
for row in data:
    print(f"{row[0]:<20} | {row[1]:<15} | {row[2]:<20}")