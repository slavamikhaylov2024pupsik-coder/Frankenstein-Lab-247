import numpy as np
from scipy.constants import k
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Параметры материала (D2: Stress-coupled oxidation)
ETA_0 = 1e14  # Pa*s
V_A = 1.5e-29 # m^3 (Activation volume)
TEMPERATURE = 1273.15 # K (Oxidation temp)

# 2. Параметры нейронной сети (D3: J-space / SNN)
BASE_THRESHOLD = -50e-3 # V
STRESS_SENSITIVITY = 1e-12 # V/Pa

def calculate_eyring_viscosity(stress_pa):
    """Calculates viscosity based on Eyring law from D2."""
    if stress_pa == 0:
        return ETA_0
    argument = (stress_pa * V_A) / (k * TEMPERATURE)
    return ETA_0 * (argument / np.sinh(argument))

def simulate_j_space_firing(stress_pa):
    """Simulates firing rate in J-space modulated by material stress."""
    viscosity = calculate_eyring_viscosity(stress_pa)
    effective_threshold = BASE_THRESHOLD + (stress_pa * STRESS_SENSITIVITY)
    firing_rate = 100 * np.exp(effective_threshold / 0.02) # Hz
    return firing_rate, viscosity

# 3. Генерация данных для артефакта
stresses = np.linspace(0, 5e8, 7) # Social stress levels in Pascals
results = []

for s in stresses:
    rate, visc = simulate_j_space_firing(s)
    efficiency = 0.94 * (1 - (s / 1e9)) 
    results.append({
        "Social_Pressure_Pa": f"{s:.2e}",
        "Eyring_Viscosity_Pa_s": f"{visc:.2e}",
        "J_Space_Firing_Hz": round(rate, 2),
        "Magnetic_Symmetry": "C3v" if s < 2e8 else "C2h",
        "Civic_Cohesion_Index": round(efficiency * 1.2, 3),
        "System_Efficiency": f"{efficiency*100:.2f}%"
    })

# SMILES для молекулярного интерфейса (Organosilicon precursor)
smiles_precursor = "CC(=O)NCCC[Si](N(C)C)(N(C)C)N(C)C"
mol = Chem.MolFromSmiles(smiles_precursor)
mw = Descriptors.MolWt(mol)

print("--- NOMP RECONSTRUCTION TABLE ---")
header = f"{'Social_Pressure_Pa':<20} | {'Eyring_Viscosity_Pa_s':<22} | {'J_Space_Firing_Hz':<20} | {'Magnetic_Symmetry':<18} | {'Civic_Cohesion_Index':<22} | {'System_Efficiency':<18}"
print(header)
print("-" * len(header))

for r in results:
    print(f"{r['Social_Pressure_Pa']:<20} | {r['Eyring_Viscosity_Pa_s']:<22} | {r['J_Space_Firing_Hz']:<20} | {r['Magnetic_Symmetry']:<18} | {r['Civic_Cohesion_Index']:<22} | {r['System_Efficiency']:<18}")

print(f"\nRECONSTRUCTED PRECURSOR SMILES: {smiles_precursor}")
print(f"MOLECULAR WEIGHT: {mw:.2f} g/mol")
print("\n# End of Entropy-Reversed Construction.")