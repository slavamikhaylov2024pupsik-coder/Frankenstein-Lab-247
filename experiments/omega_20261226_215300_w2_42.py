import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.integrate as integrate

# 1. Chemical Validation (RDKit)
smiles_monomer = "CC(=O)OC1=CC=CC=C1C(=O)O"
mol = Chem.MolFromSmiles(smiles_monomer)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

# 2. Network Topology (NetworkX)
G = nx.erdos_renyi_graph(n=10, p=0.3)
centrality = nx.degree_centrality(G)

# 3. Kinetic Simulation (SciPy)
def reaction_rate(y, t, k):
    return -k * y

t = np.linspace(0, 10, 5)
sol = integrate.odeint(reaction_rate, y0=1.0, t=t, args=(0.5,))

# 4. Output Table
print(f"{'Time':<10} | {'Concentration':<15} | {'MW':<10}")
print("-" * 40)
for i in range(len(t)):
    print(f"{t[i]:<10.2f} | {sol[i][0]:<15.4f} | {mw:<10.2f}")