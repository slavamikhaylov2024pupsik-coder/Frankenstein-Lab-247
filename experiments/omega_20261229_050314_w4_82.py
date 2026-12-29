import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import AllChem
import sympy as sp

smiles_str = "CC(C)(C1=CC=C(O)C=C1)C2=CC=C(O)C=C2"
mol = Chem.MolFromSmiles(smiles_str)
mol = Chem.AddHs(mol)
AllChem.EmbedMolecule(mol, AllChem.ETKDG())

num_atoms = mol.GetNumAtoms()
G = nx.erdos_renyi_graph(num_atoms, 0.4, seed=42)

x, y = sp.symbols('x y')
expr = sp.sin(x) * sp.cos(y)
f_sym = sp.lambdify((x, y), expr, 'numpy')

def system_ode