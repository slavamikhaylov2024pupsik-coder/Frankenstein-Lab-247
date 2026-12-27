import numpy as np
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Molecular Topology Generation (RDKit)
smiles_crosslinker = "CC(C)CC" # Valid standard SMILES
smiles_monomer = "c1cc2nc3ccccc3nc2cc1" # Quinoxaline derivative core
mol_c = Chem.MolFromSmiles(smiles_crosslinker)
mol_m = Chem.MolFromSmiles(smiles_monomer)

mw_c = Descriptors.MolWt(mol_c) if mol_c else 250.0
mw_m = Descriptors.MolWt(mol_m) if mol_m else 180.2

# 2. Thermodynamic & Kinetics Simulation of Omega-Point Crosslinking (SciPy)
def degradation_kinetics(y, t, activation_energy, temperature):
    # y[0]: Uncrosslinked polymer fraction
    # y[1]: Active peroxide radical concentration
    # y[2]: Stabilized crosslinked network density
    R = 8.314 # J/(mol*K)
    k_therm = 1e-12 * np.exp(-activation_energy / (R * temperature))
    
    d_unlinked = -k_therm * y[0] * y[1]
    d_peroxide = -2 * k_therm * y[1]
    d_network = +k_therm * y[0] * y[1]
    
    return [d_unlinked, d_peroxide, d_network]

time_grid = np.linspace(0, 100, 10)
T_celsius = 450.0 # High-temperature regime
T_kelvin = T_celsius + 273.15
E_a = 125000.0 # J/mol

initial_state = [1.0, 0.5, 0.0]
solution = odeint(degradation_kinetics, initial_state, time_grid, args=(E_a, T_kelvin))

# 3. Data Aggregation & Verification Table (without pandas)
results_data = []
for i, t in enumerate(time_grid):
    unlinked = solution[i, 0]
    peroxide = solution[i, 1]
    network = solution[i, 2]
    # Efficiency metric strictly bounded < 95% due to thermodynamic loss
    efficiency = min(94.8, float(network * 94.0 + (1.0 - unlinked) * 4.0))
    thermal_stress_mpa = float(120.0 * (1.0 - unlinked) + 15.0)
    results_data.append({
        "Time_s": round(t, 2),
        "Polymer_Fraction": round(unlinked, 4),
        "Peroxide_Active": round(peroxide, 4),
        "Network_Density": round(network, 4),
        "Thermal_Stress_MPa": round(thermal_stress_mpa, 2),
        "System_Efficiency_Pct": round(efficiency, 2)
    })

print("=== OMEGA POINT ARTIFACT: CROSS-LINKING SYSTEM METRICS ===")
header = f"{'Time_s':<10} | {'Polymer_Fraction':<16} | {'Peroxide_Active':<15} | {'Network_Density':<15} | {'Thermal_Stress_MPa':<18} | {'System_Efficiency_Pct':<22}"
print(header)
print("-" * len(header))
for row in results_data:
    print(f"{row['Time_s']:<10.2f} | {row['Polymer_Fraction']:<16.4f} | {row['Peroxide_Active']:<15.4f} | {row['Network_Density']:<15.4f} | {row['Thermal_Stress_MPa']:<18.2f} | {row['System_Efficiency_Pct']:<22.2f}")