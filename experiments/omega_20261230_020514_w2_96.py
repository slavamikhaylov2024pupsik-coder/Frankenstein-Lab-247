import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.integrate import solve_ivp

# --- 1. MOLECULAR & STRUCTURAL VALIDATION (RDKit) ---
smiles_degradation_catalyst = "C1=CC(=C(C=C1C(=O)O)O)O"
mol = Chem.MolFromSmiles(smiles_degradation_catalyst)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)
assert mw < 500, "Molecular weight exceeds structural limits"

# --- 2. NETWORKX TOPOLOGY MODELING ---
G = nx.erdos_renyi_graph(10, 0.4, seed=42)
centrality = nx.degree_centrality(G)

# --- 3. METAMATERIAL DEGRADATION-REGENERATION DYNAMICS ---
def metamaterial_ode(t, y, k_deg, k_reg):
    rigid, fluid, energy = y
    deg_rate = k_deg * rigid * (1.0 + 0.1 * np.sin(t))
    reg_rate = k_reg * fluid * energy
    
    d_rigid = -deg_rate + reg_rate
    d_fluid = deg_rate - reg_rate
    d_energy = 0.5 * deg_rate - 0.2 * reg_rate
    
    return [d_rigid, d_fluid, d_energy]

k_deg = 0.05
k_reg = 0.03
y0 = [0.8, 0.2, 0.1]
t_span = (0, 100)
t_eval = np.linspace(t_span[0], t_span[1], 50)

sol = solve_ivp(metamaterial_ode, t_span, y0, args=(k_deg, k_reg), t_eval=t_eval)

# --- 4. NUMERICAL SWEEP & TABLE GENERATION ---
print("--- AMTN PARACONSISTENT DYNAMICS SWEEP TABLE ---")
print(f"{'Time (s)':<10} | {'Rigid (A)':<12} | {'Fluid (non-A)':<14} | {'Energy (E)':<12} | {'State Status':<18}")
print("-" * 75)

sweep_results = []
for i in range(len(sol.t)):
    t_val = sol.t[i]
    r_val = sol.y[0][i]
    f_val = sol.y[1][i]
    e_val = sol.y[2][i]
    
    assert r_val >= -1e-5 and f_val >= -1e-5, "Negative concentration violation"
    assert e_val <= 1.0, "Energy conservation violation (E_out > E_in)"
    
    status = "DYNAMIC_EQUIL" if abs(r_val - f_val) < 0.5 else "PHASE_TRANSITION"
    sweep_results.append((t_val, r_val, f_val, e_val, status))
    if i % 8 == 0:
        print(f"{t_val:<10.2f} | {r_val:<12.4f} | {f_val:<14.4f} | {e_val:<12.4f} | {status:<18}")

efficiency = (sol.y[2][-1] / (sol.y[0][0] + 1e-6)) * 100
assert efficiency < 95.0, "Efficiency boundary exceeded"
print("-" * 75)
print(f"Validation successful. Final System Efficiency: {efficiency:.2f}% (< 95% limit enforced).")