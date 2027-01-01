import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.constants import R

def simulate_litho_biotic_conversion():
    # SMILES for Perfluorooctanoic acid (PFOA) - "The Target"
    pfoa_smiles = "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"
    mol = Chem.MolFromSmiles(pfoa_smiles)
    mol_weight = Descriptors.MolWt(mol)
    
    # Physics parameters
    temp_k = 373.15  # 100 Celsius (Methanopyrus range)
    pressure_pa = 20e6  # 20 MPa
    
    # Bond energies (kJ/mol)
    cf_bond_energy = 485.0
    ch_bond_energy = 413.0
    
    # Efficiency must be < 95%
    system_efficiency = 0.88
    
    # Simulation sweep: Pressure effects on reaction rate (simplified Arrhenius)
    pressures = np.linspace(1e6, 50e6, 6) # 1 to 50 MPa
    results = []

    for p in pressures:
        # Energy required for activation (Ea) decreases with pressure due to interfacial aging (D2)
        # Empirical scaling for the artifact mechanism
        ea_effective = cf_bond_energy * (1 - 0.005 * (p / 1e6))
        
        # Reaction rate proxy
        rate = np.exp(-ea_effective * 1000 / (R * temp_k)) * (p / 1e6)
        
        # Energy Balance
        e_in = ea_effective * 1.2 # Energy input (thermal + pressure)
        e_out = e_in * system_efficiency
        
        # Conservation check
        if e_out > e_in:
            e_out = e_in * 0.94
            
        results.append({
            "Pressure_MPa": p / 1e6,
            "Ea_kJ_mol": round(ea_effective, 2),
            "E_in_kJ": round(e_in, 2),
            "E_out_kJ": round(e_out, 2),
            "Efficiency": round(e_out / e_in, 3),
            "Degradation_Rate": f"{rate:.2e}"
        })

    # Output Table
    print(f"{'P (MPa)':<10} | {'Ea (kJ)':<10} | {'E_in':<10} | {'E_out':<10} | {'Eff':<10} | {'Rate'}")
    print("-" * 75)
    for res in results:
        print(f"{res['Pressure_MPa']:<10.1f} | {res['Ea_kJ_mol']:<10.2f} | {res['E_in_kJ']:<10.2f} | {res['E_out_kJ']:<10.2f} | {res['Efficiency']:<10.3f} | {res['Degradation_Rate']}")

if __name__ == "__main__":
    simulate_litho_biotic_conversion()