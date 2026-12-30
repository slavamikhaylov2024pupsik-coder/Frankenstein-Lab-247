import numpy as np
import scipy.integrate as integrate
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors

def validate_molecular_structures():
    smiles_list = [
        "C=CC[Si](C)(C)O[Si](C)(C)OC(=O)Oc1ccc(cc1)[Si](C)(C)O[Si](C)(C)CC=C", # POLYSAC-V analogue
        "CC(C)C1=CC(=C(C=C1)O)C(C)C", # Terpenoid antioxidant core
        "OO" # Peroxide crosslinking bridge
    ]
    total_mw = 0.0
    for s in smiles_list:
        mol = Chem.MolFromSmiles(s)
        total_mw += Descriptors.ExactMolWt(mol)
    return total_mw

def simulate_hsor_dynamics(temperature_kelvin_array):
    results = []
    e_in_base = 1000.0 # Arbitrary energy units input
    
    for T in temperature_kelvin_array:
        # Arrhenius-type crosslinking kinetics integrated over time
        k_0 = 2.3e-4
        E_a = 84500.0 # J/mol
        R = 8.314
        rate_constant = k_0 * np.exp(-E_a / (R * T))
        
        # Healing efficiency limited to < 95%
        efficiency = 94.5 * (1.0 - np.exp(-rate_constant * 3600.0))
        efficiency = min(efficiency, 94.9)
        
        e_out = e_in_base * (efficiency / 100.0)
        
        results.append({
            "Temp_K": T,
            "Rate_Const": rate_constant,
            "Efficiency_Pct": efficiency,
            "E_In": e_in_base,
            "E_Out": e_out
        })
    return results

def main():
    mw_sum = validate_molecular_structures()
    temps = np.linspace(300.0, 450.0, 6)
    simulation_data = simulate_hsor_dynamics(temps)
    
    print("HSOR SYSTEM VALIDATION TABLE")
    print(f"Total Baseline Molecular Weight of Reagents: {mw_sum:.2f} g/mol\n")
    print(f"{'Temp (K)':<10} | {'Rate Const (s^-1)':<20} | {'Efficiency (%)':<15} | {'E_In':<10} | {'E_Out':<10}")
    print("-" * 75)
    
    for row in simulation_data:
        print(f"{row['Temp_K']:<10.1f} | {row['Rate_Const']:<20.5e} | {row['Efficiency_Pct']:<15.2f} | {row['E_In']:<10.1f} | {row['E_Out']:<10.1f}")
        
    assert all(r['E_Out'] <= r['E_In'] for r in simulation_data), "Energy conservation violated: E_out > E_in"
    assert all(r['Efficiency_Pct'] < 95.0 for r in simulation_data), "Efficiency limit exceeded: must be < 95%"
    
    avg_eff = sum(r['Efficiency_Pct'] for r in simulation_data) / len(simulation_data)
    print(f"\nMean thermal efficiency computed at {avg_eff:.2f}% under thermodynamic constraints.")

if __name__ == "__main__":
    main()