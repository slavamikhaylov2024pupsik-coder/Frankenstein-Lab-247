import numpy as np
from scipy.integrate import odeint
import sympy as sp
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors

smiles_list = ["CCO", "c1ccccc1", "CC(=O)OC1=CC=CC=C1C(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O"]
molecules = [Chem.MolFromSmiles(s) for s in smiles_list]

data = []
for i, mol in enumerate(molecules):
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    h_acc = Descriptors.NumHAcceptors(mol)
    h_don = Descriptors.NumHDonors(mol)
    tpsa = Descriptors.TPSA(mol)
    tensor_11d = np.array([mw, logp, h_acc, h_don, tpsa, i, mw*logp, tpsa/(h_acc+1), mw/100.0, logp**2, float(i)])
    data.append(tensor_11d)

tensor_matrix = np.array(data)

def neural_ode(y, t):
    return -0.1 * y + np.sin(t)

t = np.linspace(0, 10, 5)
results = []
for row in tensor_matrix:
    sol = odeint(neural_ode, row[0], t)
    results.append(sol[-1, 0])

print(f"{'SMILES':<30} | {'MW':<10} | {'LogP':<10} | {'TPSA':<10} | {'Sim Result':<10}")
print("-" * 78)
for s, mol, res in zip(smiles_list, molecules, results):
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    tpsa = Descriptors.TPSA(mol)
    print(f"{s:<30} | {mw:<10.2f} | {logp:<10.2f} | {tpsa:<10.2f} | {res:<10.4f}")