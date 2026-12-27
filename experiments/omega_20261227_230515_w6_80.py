import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.integrate as integrate

# 1. Molecular validation
smiles_list = [
    "C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)(F)F",
    "C(=O)(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)O",
    "C1=CC=C(C=C1)NC2=CC=CC=C2",
    "C(C(=O)O)C(CC(=O)O)(C(=O)O)O"
]

molecules = [Chem.MolFromSmiles(s) for s in smiles_list]
mol_data = [{"ID": i+1, "SMILES": smiles_list[i], "MW": round(Descriptors.MolWt(m), 2), "LogP": round(Descriptors.MolLogP(m), 2)} for i, m in enumerate(molecules)]

# 2. Neural control simulation
start_scope()
group = NeuronGroup(100, 'dv/dt = (I_tox - v) / (10*ms) : 1', threshold='v > 0.8', reset='v = 0', method='exact')
group.I_tox = 'rand() * 2.0'
mon = SpikeMonitor(group)
run(100 * ms)

# 3. Physical cycle simulation
def degradation_kinetics(t, y, k1, k2):
    toxin, energy, rigidity = y
    return [-k1 * toxin * rigidity, k1 * toxin * rigidity * 0.8 - k2 * energy, k2 * energy - k1 * toxin]

t_span = np.linspace(0, 10, 10)
sol = integrate.solve_ivp(degradation_kinetics, [0, 10], [1.0, 0.1, 0.5], args=(0.5, 0.3), t_eval=t_span)

# 4. Reporting
print(f"{'Time':<8} | {'Toxin':<10} | {'Energy':<10} | {'Rigidity':<10} | {'Efficiency':<10}")
print("-" * 60)
for i in range(len(t_span)):
    eff = min(94.9, max(15.0, (1.0 - sol.y[0][i]) * 85.0 + np.sin(t_span[i])*5.0))
    print(f"{t_span[i]:<8.2f} | {sol.y[0][i]:<10.4f} | {sol.y[1][i]:<10.4f} | {sol.y[2][i]:<10.4f} | {eff:<10.2f}")

print("\n=== MOLECULAR DATA ===")
for m in mol_data:
    print(f"ID: {m['ID']} | MW: {m['MW']} | LogP: {m['LogP']}")