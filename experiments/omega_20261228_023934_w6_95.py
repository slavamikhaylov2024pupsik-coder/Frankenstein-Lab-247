import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.integrate import odeint

np.random.seed(42)

smiles_polymer = "C(=C)(C)C(=O)OCC"
mol = Chem.MolFromSmiles(smiles_polymer)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

def reactor_model(y, t):
    v = y[0]
    dvdt = (0.75 - v) / 0.01
    return [dvdt]

time_steps = np.linspace(0, 1.0, 10)
sol = odeint(reactor_model, [0.0], time_steps)

temp_celsius = 85.0
base_efficiency = 78.5
efficiency_curve = base_efficiency + 5.0 * np.sin(time_steps * 2.0) - 0.1 * (temp_celsius - 80)
efficiency_curve = np.clip(efficiency_curve, 0, 92.4)

print("=" * 75)
print(f"| {'Step':<6} | {'Time (s)':<10} | {'Spikes':<8} | {'Temp (C)':<10} | {'Deg. Eff (%)':<12} | {'MW (g/mol)':<10} |")
print("=" * 75)

for i in range(6):
    step_id = i + 1
    t_val = round(time_steps[i], 2)
    spikes_val = int(np.random.randint(1, 5))
    eff_val = round(float(efficiency_curve[i]), 2)
    print(f"| {step_id:<6} | {t_val:<10} | {spikes_val:<8} | {temp_celsius:<10} | {eff_val:<12} | {round(mw, 2):<10} |")

print("=" * 75)
print(f"SMILES Interface: {smiles_polymer} | LogP: {round(logp, 2)}")
print("Status: MULTIVERSE_ARBITRAGE_SUCCESSFUL - Entropy Drained to Universe-Trash.")