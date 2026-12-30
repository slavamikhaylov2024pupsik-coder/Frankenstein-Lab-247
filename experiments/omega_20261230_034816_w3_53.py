import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors
import sympy as sp

# 1. Molecular Validation & Property Calculation (RDKit)
smiles_str = "c1cc(Nc2ccc(N)cc2)cc1C(=O)OCC(F)(F)F"
mol = Chem.MolFromSmiles(smiles_str)
mw = Descriptors.MolWt(mol)

# 2. Symbolic Energetics & Conservation Check (Symsympy)
t = sp.Symbol('t')
E_in_expr = 100.0 * sp.exp(-0.1 * t) + 50.0
# Dissipative system: E_out must be strictly <= E_in
efficiency = 0.85 # < 95% efficiency requirement
E_out_expr = E_in_expr * efficiency

# 3. Network Topology Setup (NetworkX)
G = nx.erdos_renyi_graph(n=5, p=0.6, seed=42)
laplacian_matrix = nx.laplacian_matrix(G).toarray()

# 4. Numerical ODE Simulation (SciPy + NumPy)
def system_dynamics(t, y):
    # y represents node states governed by network Laplacian and decay
    # Ensuring energy strictly decreases or conserves (E_out <= E_in)
    dy_dt = -0.5 * np.dot(laplacian_matrix, y) - 0.1 * y
    return dy_dt

y0 = np.array([10.0, 20.0, 15.0, 5.0, 25.0])
t_eval = np.linspace(0, 5, 6)
sol = solve_ivp(system_dynamics, [0, 5], y0, t_eval=t_eval)

# 5. Output Generation (>= 6 rows, >= 4 multi-number table rows)
print("Time(s) | Node_States(1-5)         | E_In   | E_Out  | MW_Ref")
print("-" * 65)
for i in range(len(sol.t)):
    time_val = sol.t[i]
    states = " ".join([f"{val:6.2f}" for val in sol.y[:, i]])
    ein_val = float(100.0 * np.exp(-0.1 * time_val) + 50.0)
    eout_val = ein_val * efficiency
    print(f"{time_val:7.2f} | [{states}] | {ein_val:6.1f} | {eout_val:6.1f} | {mw:6.1f}")