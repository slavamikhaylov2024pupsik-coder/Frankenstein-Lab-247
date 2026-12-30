import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.constants import calorie

def simulate_system():
    # 1. Molecular Validation (RDKit)
    oxidizer_smiles = 'OO' # Hydrogen Peroxide
    mol = Chem.MolFromSmiles(oxidizer_smiles)
    mol_weight = Descriptors.ExactMolWt(mol)

    # 2. Physics Constants & Energy Conservation
    # Enthalpy of H2O2 decomposition: ~98 kJ/mol
    delta_h_decomposition = 98000  # J/mol
    
    # Simulation Parameters
    concentrations = np.linspace(0.1, 0.9, 6)  # H2O2 Concentration in solution
    efficiency_max = 0.945  # Efficiency < 95%
    
    results = []

    for c in concentrations:
        # Energy input (Chemical potential)
        e_in = c * delta_h_decomposition
        
        # Simulated losses (entropy/thermal dissipation)
        # Non-linear scaling of losses at high concentrations
        loss_factor = 0.05 + (c * 0.1)
        efficiency = efficiency_max - loss_factor
        
        e_out = e_in * efficiency
        
        # Enforce E_out <= E_in
        if e_out > e_in:
            e_out = e_in
            
        results.append({
            "H2O2_Conc": round(c, 2),
            "E_In_kJ": round(e_in / 1000, 2),
            "E_Out_kJ": round(e_out / 1000, 2),
            "Efficiency": round(efficiency, 3),
            "Entropy_Loss": round((e_in - e_out) / 1000, 2),
            "State": "NOMINAL" if efficiency > 0.6 else "DEGRADED"
        })

    # 3. Output Table (Numerical Sweep)
    header = f"{'Conc':<10} | {'E_In (kJ)':<12} | {'E_Out (kJ)':<12} | {'Eff':<10} | {'Loss (kJ)':<10}"
    print(header)
    print("-" * len(header))
    
    for row in results:
        print(f"{row['H2O2_Conc']:<10} | {row['E_In_kJ']:<12} | {row['E_Out_kJ']:<12} | {row['Efficiency']:<10} | {row['Entropy_Loss']:<10}")

    # Spiking Neural Logic (Simplified Representation)
    # Each spike is a release of volume V leading to work W
    trigger_threshold = 0.45
    print("\n[NEURAL_LOGIC_CHECK]")
    for r in results:
        if r['H2O2_Conc'] > trigger_threshold:
            activation = "PULSE_FIRED"
        else:
            activation = "QUIESCENT"
        print(f"Conc {r['H2O2_Conc']}: {activation}")

if __name__ == "__main__":
    simulate_system()