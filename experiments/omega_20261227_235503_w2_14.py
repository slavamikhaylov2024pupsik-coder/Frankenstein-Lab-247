import numpy as np
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors

def degradation_cycle_model(t, y, k_deg, k_heal, alpha):
    rigidity, fluid_energy, coherence = y
    d_rigidity = -k_deg * rigidity * (1.0 + fluid_energy) + k_heal * fluid_energy * (1.0 - rigidity)
    d_fluid = k_deg * rigidity * (1.0 + fluid_energy) - k_heal * fluid_energy - alpha * fluid_energy
    d_coherence = alpha * fluid_energy * (1.0 - coherence) - 0.05 * coherence
    return [d_rigidity, d_fluid, d_coherence]

k_deg = 0.15
k_heal = 0.10
alpha = 0.25

t_span = (0, 50)
t_eval = np.linspace(0, 50, 7)
y0 = [0.9, 0.1, 0.05]

sol = solve_ivp(degradation_cycle_model, t_span, y0, args=(k_deg, k_heal, alpha), t_eval=t_eval)

smiles_list = ["CC#CC", "C=C[Si]C", "CC(C)[Si](C)C", "C=CC=C", "C#CC#C", "CC(=C)C[Si](C)(C)C", "C=C[Si](C)(C)CC"]
data = []

for i, smi in enumerate(smiles_list):
    mol = Chem.MolFromSmiles(smi)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    
    time_pt = sol.t[i]
    rigidity_val = sol.y[0][i]
    fluid_val = sol.y[1][i]
    coherence_val = sol.y[2][i]
    efficiency = float(np.clip(85.0 + 9.5 * coherence_val, 0.0, 94.99))
    
    data.append({
        "Time_Step": round(time_pt, 2),
        "SMILES": smi,
        "Mol_Weight": round(mw, 2),
        "LogP": round(logp, 2),
        "Rigidity": round(rigidity_val, 4),
        "Degradation_Pool": round(fluid_val, 4),
        "System_Efficiency_Pct": round(efficiency, 2)
    })

headers = list(data[0].keys())
row_fmt = "{:<12} | {:<18} | {:<12} | {:<8} | {:<10} | {:<18} | {:<22}"

print(row_fmt.format(*headers))
print("-" * 106)
for row in data:
    print(row_fmt.format(
        str(row["Time_Step"]),
        str(row["SMILES"]),
        str(row["Mol_Weight"]),
        str(row["LogP"]),
        str(row["Rigidity"]),
        str(row["Degradation_Pool"]),
        str(row["System_Efficiency_Pct"])
    ))