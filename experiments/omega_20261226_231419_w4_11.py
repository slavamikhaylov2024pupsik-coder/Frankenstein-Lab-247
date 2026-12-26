import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx
import sympy as sp
from rdkit import Chem

# Define a simple Leaky Integrate-and-Fire (LIF) neuron model
def lif_neuron(t, v, i_ext, tau=20.0, v_rest=-70.0, r=1.0):
    return (-(v - v_rest) + r * i_ext) / tau

# Setup Network
G = nx.erdos_renyi_graph(n=5, p=0.5)
nodes = list(G.nodes())
v_init = np.full(len(nodes), -70.0)
t_span = (0, 50)

# Simulate
sol = solve_ivp(lif_neuron, t_span, v_init, args=(10.0,), t_eval=np.linspace(0, 50, 5))

# RDKit Molecule representation
mol = Chem.MolFromSmiles('CCO')
formula = Chem.rdMolDescriptors.CalcMolFormula(mol)

# SymPy symbolic calculation
x = sp.symbols('x')
expr = sp.diff(x**2 + 3*x, x)

# Print Table
print(f"{'Time':<10} | {'Node 0 V':<10} | {'Node 1 V':<10} | {'Formula':<10} | {'Derivative':<10}")
print("-" * 60)
for i in range(len(sol.t)):
    print(f"{sol.t[i]:<10.2f} | {sol.y[0,i]:<10.2f} | {sol.y[1,i]:<10.2f} | {formula:<10} | {expr}")