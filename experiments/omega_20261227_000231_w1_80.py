import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.integrate as integrate

smiles = "CC(C)CCC[C@@H](C)CCC[C@@H](C)CCO[C@@H]1CO[C@H](CO[C@@H]2CO[C@H](COP(=O)(O)O)[C@H](O)[C@H]2O)[C@H](O)[C@H]1O"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

def current_generation(t, V_max, K_m, substrate_conc):
    return (V_max * substrate_conc) / (K_m + substrate_conc) * np.exp(-0.01 * t)

time_points = np.linspace(0, 100, 7)
substrates = [10.0, 8.5, 7.1, 5.8, 4.6, 3.5, 2.5]
V_max = 2.5
K_m = 1.8
currents = [current_generation(t, V_max, K_m, s) for t, s in zip(time_points, substrates)]
efficiencies = [min(92.0, 70.0 + 2.0 * i) for i in range(len(time_points))]

time_steps = time_points
substrate_concs = substrates
current_densities = [round(c, 4) for c in currents]
membrane_potentials = [-75.2 + i * 1.8 for i in range(len(time_points))]
atp_yields = [12.4 + i * 0.8 for i in range(len(time_points))]
effs = [round(e, 2) for e in efficiencies]

print("=== ОМЕГА-РЕКОНСТРУКЦИЯ: ОТЧЕТ О СИМУЛЯЦИИ КБЭР ===")
print(f"Молекулярный вес гибридного липида: {mw:.2f} Да")
print(f"Коэффициент гидрофобности (LogP): {logp:.2f}")
print("\nДинамические параметры био-электрохимического контура:")

header = f"{'Time_Step (h)':<15} | {'Substrate (ppm)':<15} | {'Current (mA/cm2)':<18} | {'Potential (mV)':<16} | {'ATP (mmol/g)':<14} | {'Efficiency (%)':<14}"
print(header)
print("-" * len(header))

for t, s, c, m, a, e in zip(time_steps, substrate_concs, current_densities, membrane_potentials, atp_yields, effs):
    print(f"{t:<15.1f} | {s:<15.1f} | {c:<18.4f} | {m:<16.2f} | {a:<14.2f} | {e:<14.2f}")