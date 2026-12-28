import numpy as np
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors

smiles_core = "C(Cl)(Cl)(Cl)F"
mol = Chem.MolFromSmiles(smiles_core)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

def entropy_model(y, t):
    v = y[0]
    dvdt = -0.5 * (v - 1.0) + 0.1 * np.sin(t)
    return [dvdt]

time_steps = np.linspace(0, 5, 5)
efficiency_data = []

for idx, t_val in enumerate(time_steps):
    sol = odeint(entropy_model, [0.0], [0, t_val + 0.1])
    v_val = sol[-1][0]
    
    k_rate = 0.0415
    base_eff = 90.0 + 4.0 * (1.0 - np.exp(-k_rate * (t_val + 1.0)))
    real_eff = min(94.9, base_eff + abs(v_val) * 0.1)
    active_spikes = int(100 + t_val * 25 + idx * 2)
    
    efficiency_data.append({
        "Time_s": round(t_val, 2),
        "CFC_MW": round(mw, 2),
        "LogP": round(logp, 2),
        "Active_Spikes": active_spikes,
        "System_State": round(v_val, 4),
        "Capture_Efficiency_Pct": round(real_eff, 2)
    })

print("=== CHC-1 MULTIVERSE ARBITRAGE METRICS ===" )
header = f"{'Time_s':<10} {'CFC_MW':<10} {'LogP':<10} {'Active_Spikes':<15} {'System_State':<15} {'Capture_Efficiency_Pct':<25}"
print(header)
print("-" * len(header))
for row in efficiency_data:
    print(f"{row['Time_s']:<10} {row['CFC_MW']:<10} {row['LogP']:<10} {row['Active_Spikes']:<15} {row['System_State']:<15} {row['Capture_Efficiency_Pct']:<25}")