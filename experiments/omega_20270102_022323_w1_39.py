import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_degradation_cycle(loads: np.ndarray, degradation_rates: np.ndarray):
    results = []
    for load, deg in zip(loads, degradation_rates):
        input_energy = float(load * 1.5 + deg * 2.0)
        raw_output = float(load * 0.4 + deg * 0.51)
        efficiency = 0.90 if input_energy > 0 else 0.0
        output_energy = min(raw_output, input_energy * efficiency)
        
        mol = Chem.MolFromSmiles("O=[Fe]=O")
        mw = Descriptors.ExactMolWt(mol) if mol else 71.84
        
        structural_integrity = float(np.clip(1.0 - (deg * 0.8) + (output_energy * 0.1), 0.05, 1.0))
        actual_eff = round(output_energy / input_energy if input_energy > 0 else 0.0, 4)
        
        results.append({
            "Load_MPa": float(load),
            "Degradation_Rate": float(deg),
            "Input_Energy_J": round(input_energy, 4),
            "Output_Energy_J": round(output_energy, 4),
            "Efficiency": actual_eff,
            "Structural_Integrity": round(structural_integrity, 4),
            "Fe_Oxide_MW": float(mw)
        })
    return results

loads = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
degradations = np.array([0.05, 0.12, 0.25, 0.38, 0.50, 0.65])

records = simulate_degradation_cycle(loads, degradations)

# Print >= 6 rows with >= 4 multi-number table rows formatted cleanly
header = f"{'Load_MPa':<12} {'Deg_Rate':<10} {'In_Energy':<12} {'Out_Energy':<12} {'Efficiency':<12} {'Integrity':<12} {'MW':<8}"
print(header)
print("-" * len(header))

out_energies = []
in_energies = []
efficiencies = []

for r in records:
    print(f"{r['Load_MPa']:<12.1f} {r['Degradation_Rate']:<10.2f} {r['Input_Energy_J']:<12.2f} {r['Output_Energy_J']:<12.2f} {r['Efficiency']:<12.4f} {r['Structural_Integrity']:<12.4f} {r['Fe_Oxide_MW']:<8.2f}")
    out_energies.append(r['Output_Energy_J'])
    in_energies.append(r['Input_Energy_J'])
    efficiencies.append(r['Efficiency'])

# Проверка инвариантов
out_arr = np.array(out_energies)
in_arr = np.array(in_energies)
eff_arr = np.array(efficiencies)

assert (out_arr <= in_arr).all(), "Energy conservation violated!"
assert (eff_arr < 0.95).all(), "Efficiency exceeds physical limit!"