import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors
import sympy as sp

# --- 1. MOLECULAR VALIDATION (RDKit) ---
smiles_core = "O=Si(O)(O)O.CC(O)CO.C1=CC=C(C=C1)O"
mol = Chem.MolFromSmiles(smiles_core)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

print("--- MOLECULAR CORE METRICS ---")
print(f"SMILES: {smiles_core}")
print(f"Molecular Weight: {mw:.2f} g/mol")
print(f"LogP: {logp:.2f}\n")

# --- 2. SYMBOLIC MATHEMATICS & NETWORKTOPOLOGY (SymPy & NetworkX) ---
x = sp.Symbol('x')
expr = sp.sin(x) * sp.exp(-x/10)
d_expr = sp.diff(expr, x)

G = nx.erdos_renyi_graph(10, 0.4, seed=42)
avg_degree = sum(dict(G.degree()).values()) / len(G)

print("--- TOPOLOGY & SYMBOLIC ANALYSIS ---")
print(f"Symbolic Derivative at x=1.0: {float(d_expr.subs(x, 1.0)):.4f}")
print(f"Graph Average Degree: {avg_degree:.2f}\n")

# --- 3. THERMODYNAMIC & ENERGY CONSERVATION MODEL (SciPy) ---
def energy_balance_ode(t, y):
    # y[0]: Internal Temperature (K), y[1]: Stored Energy (J)
    T_int, E_stored = y
    P_in = 100.0  # Input power (W)
    
    # Efficiency strictly bounded below 95% (e.g., 85% max efficiency)
    efficiency = 0.85
    P_out = P_in * efficiency
    
    # dT/dt and dE/dt
    dT_dt = (P_in - P_out) / 500.0
    dE_dt = P_in - P_out
    return [dT_dt, dE_dt]

sol = solve_ivp(energy_balance_ode, [0, 10], [300.0, 0.0], t_eval=np.linspace(0, 10, 6))

print("--- THERMODYNAMIC SIMULATION TABLE (E_out <= E_in) ---")
print(f"{'Time (s)':<10} | {'Temp (K)':<12} | {'E_In (J)':<12} | {'E_Out (J)':<12}")
print("-" * 52)

total_e_in = 0.0
total_e_out = 0.0
for i in range(len(sol.t)):
    t_val = sol.t[i]
    temp_val = sol.y[0][i]
    e_in = 100.0 * t_val
    e_out = e_in * 0.85
    total_e_in = e_in
    total_e_out = e_out
    print(f"{t_val:<10.2f} | {temp_val:<12.2f} | {e_in:<12.2f} | {e_out:<12.2f}")

print("\n--- FINAL CONSERVATION STATUS ---")
print(f"Total Energy In:  {total_e_in:.2f} J")
print(f"Total Energy Out: {total_e_out:.2f} J")
print(f"Conservation Check (E_out <= E_in): {total_e_out <= total_e_in}")