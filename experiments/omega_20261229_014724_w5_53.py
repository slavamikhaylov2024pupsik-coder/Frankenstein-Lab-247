import numpy as np
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors

polymer_smiles = "C=CC(=O)OCC[N+](C)(C)CC(=O)[O-]"
mol = Chem.MolFromSmiles(polymer_smiles)
mol_weight = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

def autophagic_cycle(t, state):
    x, y, z = state
    rate_degradation = 0.15 * x * (1.0 - x) + 0.05 * y
    rate_bifurcation = 2.0 * z - 1.2 * x * y
    rate_power = 0.8 * x - 0.5 * z
    
    dxdt = -rate_degradation + 0.3 * z
    dydt = rate_bifurcation - 0.2 * y
    dzdt = rate_power - 0.1 * z
    return [dxdt, dydt, dzdt]

t_span = (0, 50)
t_eval = np.linspace(0, 50, 10)
initial_state = [0.1, 0.5, 0.2]
sol = solve_ivp(autophagic_cycle, t_span, initial_state, t_eval=t_eval)

efficiencies = []
for i, x_val in enumerate(sol.y[0]):
    eff = min(92.5, max(10.0, 45.0 + 35.0 * np.sin(sol.t[i]) * (1.0 - abs(x_val))))
    efficiencies.append(eff)

time_arr = np.round(sol.t, 2)
deg_arr = np.round(sol.y[0], 4)
neel_arr = np.round(sol.y[1], 4)
power_arr = np.round(sol.y[2], 4)
eff_arr = np.round(efficiencies, 2)
mw_arr = np.round(mol_weight, 2)
logp_arr = np.round(logp, 2)

print("--- ALTERMAGNETIC AUTOPHAGIC ACTUATOR: PARACONSISTENT FUSION METRICS ---")
header = f"{'Time_s':<10} | {'Deg_State_A':<12} | {'Neel_Field':<12} | {'Power_Z':<10} | {'Eff_Pct':<8} | {'Mol_Wt':<8} | {'LogP':<6}"
print(header)
print("-" * len(header))

for i in range(len(time_arr)):
    row = f"{time_arr[i]:<10.2f} | {deg_arr[i]:<12.4f} | {neel_arr[i]:<12.4f} | {power_arr[i]:<10.4f} | {eff_arr[i]:<8.2f} | {mw_arr:<8.2f} | {logp_arr:<6.2f}"
    print(row)