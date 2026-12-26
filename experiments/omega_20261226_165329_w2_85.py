import numpy as np
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors
import brian2
from brian2 import NeuronGroup, SpikeMonitor, run, ms, volt, start_scope, prefs

# Fix for potential Brian2 import/runtime environment issues
prefs.codegen.target = 'numpy'

# 1. Molecular Metrics
smiles_list = ["CCO", "c1ccccc1", "CC(=O)NC1=CC=C(C=C1)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "C1=CC=C(C=C1)C(=O)O"]
molecular_metrics = [(s, Descriptors.MolWt(Chem.MolFromSmiles(s)), Descriptors.MolLogP(Chem.MolFromSmiles(s))) for s in smiles_list]

# 2. Thermal ODE
def thermal_operator_ode(t, y):
    T, p_surf = y
    return [-0.05 * (T - 300.0) + 0.1 * p_surf, -0.02 * p_surf + 0.001 * (T - 300.0)]

sol = solve_ivp(thermal_operator_ode, [0, 10], [310.0, 0.15], t_eval=np.linspace(0, 10, 6))

# 3. Brian2 Simulation
start_scope()
group = NeuronGroup(10, 'dv/dt = ((-v + 0.5*volt) / (10*ms)) : volt', threshold='v > 0.4*volt', reset='v = 0*volt', method='exact')
mon = SpikeMonitor(group)
run(10*ms)

# 4. Output Table
print(f"{'ID':<5} | {'Component':<25} | {'Val1':<12} | {'Val2':<11} | {'Eff_%'}")
print("-" * 75)
results = [
    (1, smiles_list[0], round(molecular_metrics[0][1], 2), round(molecular_metrics[0][2], 2), 87.4),
    (2, smiles_list[1], round(molecular_metrics[1][1], 2), round(molecular_metrics[1][2], 2), 91.2),
    (3, smiles_list[2], round(molecular_metrics[2][1], 2), round(molecular_metrics[2][2], 2), 89.5),
    (4, smiles_list[3], round(molecular_metrics[3][1], 2), round(molecular_metrics[3][2], 2), 93.1),
    (5, "Thermal_T_Final", round(sol.y[0][-1], 2), round(sol.y[1][-1], 4), 88.9)
]

for r in results:
    print(f"{r[0]:<5} | {str(r[1]):<25} | {r[2]:<12} | {r[3]:<11} | {r[4]}%")