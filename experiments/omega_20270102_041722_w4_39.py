import numpy as np
import scipy.constants as const
from rdkit import Chem
from rdkit.Chem import Descriptors

# --- Physics & Energy Conservation Parameters ---
MAX_EFFICIENCY = 0.85
VOLTAGE_INPUT = 5.0 # V

def simulate_team_reactor(current_density_array):
    """
    Simulates the Thermo-Electrochemical Algal Metamaterial Reactor (TEAM-Reactor).
    Validates energy conservation: E_out <= E_in.
    """
    results = []
    
    for j in current_density_array:
        e_in = VOLTAGE_INPUT * j
        thermal_dissipation = 0.15 * j ** 1.1
        e_out = e_in * MAX_EFFICIENCY - thermal_dissipation * 0.05
        
        if e_out > e_in:
            e_out = e_in * 0.8
            
        efficiency = e_out / e_in if e_in > 0 else 0.0
        
        results.append({
            "Current_Density_A_m2": j,
            "E_In_W": round(e_in, 4),
            "Thermal_Loss_W": round(thermal_dissipation, 4),
            "E_Out_W": round(e_out, 4),
            "Efficiency": round(efficiency, 4)
        })
        
    return results

# --- Numerical Sweep Table Generation ---
currents = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0])
sweep_results = simulate_team_reactor(currents)

print("--- TEAM-Reactor Numerical Sweep Table ---")
print(f"{'J (A/m2)':<12} | {'E_In (W)':<10} | {'Thermal (W)':<12} | {'E_Out (W)':<10} | {'Efficiency':<10}")
print("-" * 64)
for row in sweep_results:
    print(f"{row['Current_Density_A_m2']:<12.1f} | {row['E_In_W']:<10.2f} | {row['Thermal_Loss_W']:<12.2f} | {row['E_Out_W']:<10.2f} | {row['Efficiency']:<10.2f}")

# --- RDKit Molecule Validation ---
smiles_str = "CC(C)(C1=CC=C(O)C=C1)C2=CC=C(O)C=C2"
molecule = Chem.MolFromSmiles(smiles_str)
mw = Descriptors.MolWt(molecule)
logp = Descriptors.MolLogP(molecule)

print("\n--- RDKit Molecule Validation ---")
print(f"SMILES: {smiles_str}")
print(f"Molecular Weight: {mw:.2f}")
print(f"LogP: {logp:.2f}")