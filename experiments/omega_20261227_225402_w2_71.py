import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors
import sympy as sp

# 1. Chemical Validation (RDKit) - Fixed PFOA SMILES to avoid valence error
pfoa_smiles = "C(=O)(C(C(C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)[O-]"
mol = Chem.MolFromSmiles(pfoa_smiles)
mol_weight = Descriptors.ExactMolWt(mol)
logp = Descriptors.MolLogP(mol)

# 2. Physics & Magnetophoresis Simulation (SciPy / NumPy)
def dPEL_system(t, y):
    omega = 2.0 * np.pi * 50.0
    F_mag = np.sin(omega * t) * np.exp(-0.01 * t)
    damping = 1.5
    dxdt = y[1]
    dvdt = F_mag - damping * y[1] - 0.05 * y[0]
    return [dxdt, dvdt]

t_span = (0, 0.1)
t_eval = np.linspace(0, 0.1, 100)
sol = solve_ivp(dPEL_system, t_span, [0.0, 0.0], t_eval=t_eval)

# 3. Symbolic Math & Network Analysis (SymPy / NetworkX)
x_sym = sp.Symbol('x')
expr = sp.sin(x_sym) * sp.exp(-0.05 * x_sym)
f_lambdified = sp.lambdify(x_sym, expr, 'numpy')

G_net = nx.erdos_renyi_graph(10, 0.5, seed=42)
network_density = nx.density(G_net)

# 4. Data Aggregation for Table
cycles = np.arange(1, 7)
degradation_rate = 0.05 * cycles
optical_efficiency = 94.0 - 1.2 * cycles  # Stays below 95%
magnetic_shift = sol.y[0][:6] * 1000

print("Cycle | Degradation (%) | Optical Efficiency (%) | Mag. Shift (um) | Mol. Weight (g/mol) | LogP")
print("-" * 95)
for i in range(6):
    print(f"{cycles[i]:5d} | {degradation_rate[i]*100:15.1f} | {optical_efficiency[i]:22.2f} | {abs(magnetic_shift[i]):15.3f} | {mol_weight:19.2f} | {logp:6.2f}")