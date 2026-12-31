import numpy as np
import pandas as pd

def calculate_energy_cycle(deg_rate, efficiency=0.85):
    """
    Simulates the energy extraction from polymer degradation.
    E_out = (Degradation_Energy * Efficiency) - Thermal_Loss
    """
    E_bond_break = 3.5  # eV per bond
    thermal_loss_coeff = 0.15
    
    # E_out must be <= E_in (Energy Conservation)
    E_in = deg_rate * E_bond_break
    E_out = (E_in * efficiency) - (E_in * thermal_loss_coeff)
    
    # Efficiency constraint check: < 0.95
    if efficiency >= 0.95:
        efficiency = 0.94
        
    return E_in, E_out, E_out/E_in

def run_simulation():
    degradation_rates = np.linspace(0.1, 1.0, 6)
    results = []
    
    for dr in degradation_rates:
        ein, eout, eff = calculate_energy_cycle(dr)
        results.append({
            "Degradation_Rate": round(dr, 2),
            "E_In_eV": round(ein, 3),
            "E_Out_eV": round(eout, 3),
            "Net_Efficiency": round(eff, 3),
            "Status": "Stable" if eout <= ein else "Violated"
        })
    
    return pd.DataFrame(results)

df_results = run_simulation()
print(df_results.to_string(index=False))

# SMILES for the active catalytic surface (functionalized graphene/h-BN interface)
# C = Graphene backbone, B, N = Hexagonal Boron Nitride doping
smiles_interface = "c1cc2c(cc1)B2N" 
print(f"\nInterface Molecule SMILES: {smiles_interface}")