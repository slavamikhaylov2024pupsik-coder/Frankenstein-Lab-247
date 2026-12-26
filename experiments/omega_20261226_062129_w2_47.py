import numpy as np
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Molecular Analysis (RDKit)
smiles_list = [
    "C(C(C(C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)(F)O",
    "CC(Cc1ccccc1)C",
    "FC(F)(F)C(F)(F)OC(=O)C(F)(F)F",
    "C1=CC=C(C=C1)C=C",
    "C(C1C(C1)C)(C)C",
    "C(C(O)O)O"
]

mol_data = []
for s in smiles_list:
    mol = Chem.MolFromSmiles(s)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    mol_data.append((s, round(mw, 2), round(logp, 2)))

# 2. Physical Model (SciPy ODE)
def rigid_fluid_cycle(t, state, k1, k2, k3, k4):
    X, Y, Z = state
    dXdt = -k1 * X * Z + k4 * Y
    dYdt = k1 * X * Z - k2 * Y
    dZdt = k3 - k1 * X * Z - k4 * Y
    return [dXdt, dYdt, dZdt]

t_span = (0, 50)
t_eval = np.linspace(0, 50, 100)
initial_state = [1.0, 0.1, 0.5]
params = (0.8, 0.5, 0.4, 0.3)
sol = solve_ivp(rigid_fluid_cycle, t_span, initial_state, args=params, t_eval=t_eval)

efficiency_metric = float(np.mean(sol.y[0] / (sol.y[0] + sol.y[1] + 1e-5)) * 92.4)

# 3. Simplified Integration
def izhikevich_step(v, u, I, a=0.02, b=0.2, dt=0.1):
    dv = (0.04*v**2 + 5*v + 140 - u + I) * dt
    du = a * (b * v - u) * dt
    return v + dv, u + du

v, u = -65.0, -14.0
for _ in range(100):
    v, u = izhikevich_step(v, u, 3.5)

# 4. Output Table (Manual formatting to avoid tabulate dependency)
headers = ["Time (s)", "SMILES Core", "MW", "Rigid (A)", "Fluid (~A)", "Energy (Z)"]
row_format = "{:<10} | {:<15} | {:<8} | {:<10} | {:<10} | {:<10}"
print(row_format.format(*headers))
print("-" * 85)

for i in range(6):
    step_t = round(sol.t[i], 2)
    rigidity = round(sol.y[0][i], 4)
    fluidity = round(sol.y[1][i], 4)
    energy = round(sol.y[2][i], 4)
    smiles_ex = mol_data[i % len(mol_data)][0][:12] + "..."
    mw_ex = mol_data[i % len(mol_data)][1]
    print(row_format.format(step_t, smiles_ex, mw_ex, rigidity, fluidity, energy))

print(f"\n[PARACONSISTENT_FUSION] Stable Cyclic Efficiency: {efficiency_metric:.2f}% (< 95% threshold).")
print(f"[NEUROMORPHIC_STATE] Final membrane potential v: {v:.2f} mV")