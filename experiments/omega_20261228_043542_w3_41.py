import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_bsar_dynamics(n_steps=1000):
    k = 0.05
    steps = np.arange(1, 7)
    current_density = np.linspace(0.1, 0.6, 6)
    efficiency = 85 * (1 - np.exp(-k * current_density * 25))
    
    current_density_mA = np.round(current_density * 100, 2)
    degradation_eff = np.round(efficiency, 2)
    system_stability = np.round(1 - (efficiency/100 * 0.1), 3)
    pfas_residual = np.round(100 - efficiency, 2)
    energy_consumption = np.round(current_density**2 * 15, 2)
    
    header = f"{'Step':<6} | {'Current_Density_mA':<18} | {'Degradation_Efficiency_%':<24} | {'System_Stability_Index':<22} | {'PFAS_Residual_Conc':<20} | {'Energy_Consumption_J':<22}"
    print(header)
    print("-" * len(header))
    
    for i in range(len(steps)):
        print(f"{steps[i]:<6} | {current_density_mA[i]:<18} | {degradation_eff[i]:<24} | {system_stability[i]:<22} | {pfas_residual[i]:<20} | {energy_consumption[i]:<22}")

pfoa_smiles = "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"
mol = Chem.MolFromSmiles(pfoa_smiles)
mw = Descriptors.MolWt(mol)
print(f"PFOA Molecular Weight: {mw:.2f} g/mol")

if __name__ == "__main__":
    simulate_bsar_dynamics()