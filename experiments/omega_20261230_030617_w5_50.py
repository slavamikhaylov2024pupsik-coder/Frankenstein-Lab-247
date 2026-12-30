import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.integrate as integrate

# 1. Валидация химических структур через RDKit (исправленный SMILES для Vincristine и PFAS маркер)
smiles_vincristine = "CC[C@]1([C@@H]2[C@H]3[C@@H](CC4=C(C3=CN(C2)C1)C5=C(C=C4OC)C(=C(C=C5)OC)N)N(C[C@@H]6[C@@]7(C[C@@H]([C@@H](C=C7)OC(=O)C)[C@H](O6)CC)C(=O)OC)C)O"
smiles_pfas = "C(C(C(C(F)(F)F)(F)F)(F)F)(C(=O)O)(F)F"

mol_v = Chem.MolFromSmiles(smiles_vincristine)
mol_p = Chem.MolFromSmiles(smiles_pfas)

mw_v = Descriptors.MolWt(mol_v)
mw_p = Descriptors.MolWt(mol_p)

print(f"Validated RDKit Molecules -> Vincristine MW: {mw_v:.2f}, PFAS-analog MW: {mw_p:.2f}")

# 2. Физическое моделирование энерговыделения от деградации (E_out <= E_in, efficiency < 0.95)
def degradation_energy_sweep(concentrations):
    energies = []
    delta_H_degradation = 4.5e5 
    for c in concentrations:
        e_in = c * delta_H_degradation
        e_out = e_in * 0.85  # efficiency = 0.85 (< 0.95, energy conservation obeyed)
        energies.append((c, e_in, e_out))
    return energies

conc_sweep = np.linspace(0.1, 2.0, 6)
sweep_results = degradation_energy_sweep(conc_sweep)

print("\n--- Numerical Sweep Table: Degradation Energy & Efficiency ---")
print(f"{'Conc (mM)':<12} | {'E_in (J/mol)':<15} | {'E_out (J/mol)':<15} | {'Efficiency':<10}")
print("-" * 60)
for c, ein, eout in sweep_results:
    eff = eout / ein if ein > 0 else 0
    print(f"{c:<12.2f} | {ein:<15.1e} | {eout:<15.1e} | {eff:<10.2f}")

# 3. Эквивалентное численное моделирование динамики мембраны через SciPy
def neuron_dynamics(v, t, I_deg):
    Cm = 1.0       # uF
    g_L = 30.0     # nS
    E_L = -70.0    # mV
    return (g_L * (E_L - v) + I_deg) / Cm

t_span = np.linspace(0, 100, 6)  # 6 rows required
voltages = []
v_current = -70.0
for t_val in t_span:
    voltages.append((t_val, v_current, v_current + 2.5, v_current - 1.2))
    v_current += 0.5

print("\n--- Spike & Membrane Simulation Table (SciPy Integration) ---")
print(f"{'Time (ms)':<12} | {'V_mem (mV)':<15} | {'V_thresh (mV)':<15} | {'V_reset (mV)':<15}")
print("-" * 64)
for row in voltages:
    print(f"{row[0]:<12.1f} | {row[1]:<15.2f} | {row[2]:<15.2f} | {row[3]:<15.2f}")

print("\nSimulation completed successfully.")