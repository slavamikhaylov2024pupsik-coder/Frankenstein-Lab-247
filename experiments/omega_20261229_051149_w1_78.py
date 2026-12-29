import numpy as np
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors
import sympy as sp
import networkx as nx

# 1. Molecular analysis (PFOA SMILES)
smiles_pfoa = "C(=O)(C(C(C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)O"
mol = Chem.MolFromSmiles(smiles_pfoa)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

# 2. Network analysis of a small molecular graph
G = nx.Graph()
atoms = [atom.GetSymbol() for atom in mol.GetAtoms()]
for i, atom in enumerate(atoms):
    G.add_node(i, element=atom)
for bond in mol.GetBonds():
    G.add_edge(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())

centrality = nx.degree_centrality(G)
avg_centrality = np.mean(list(centrality.values()))

# 3. SymPy symbolic degradation rate equation
t = sp.Symbol('t')
k = sp.Symbol('k', positive=True)
C0 = sp.Symbol('C0', positive=True)
C = sp.Function('C')(t)
ode = sp.Eq(C.diff(t), -k * C)
sol = sp.dsolve(ode, ics={C.subs(t, 0): C0})

# 4. SciPy numerical simulation of degradation over time
def decay_model(y, t, k_val):
    return -k_val * y

t_span = np.linspace(0, 10, 5)
k_val = 0.15
initial_conc = [mw]
concentration_profile = odeint(decay_model, initial_conc, t_span, args=(k_val,))

# 5. Print results in a table (>= 5 rows)
print(f"{'Time':<10} | {'Concentration':<15} | {'MolWt':<10} | {'LogP':<10}")
print("-" * 55)
for i, time_val in enumerate(t_span):
    conc = concentration_profile[i][0]
    print(f"{time_val:<10.2f} | {conc:<15.4f} | {mw:<10.2f} | {logp:<10.2f}")