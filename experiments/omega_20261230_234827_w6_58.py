import numpy as np
import scipy.optimize
import rdkit
from rdkit import Chem

# Physical parameters for the AMC (Active Membrane Capacitor)
# Energy conservation: E_out = (E_harvested - E_loss) * efficiency
# Efficiency < 0.95 imposed by entropy constraints
def simulate_energy_cycle(humidity_levels, temp_delta):
    efficiency = 0.88
    # E_in: Atmospheric water harvesting energy (J)
    e_in = humidity_levels * 0.5 + temp_delta * 0.2
    # E_loss: Degradation enthalpy
    e_loss = 0.15 * e_in
    # E_out: Output energy
    e_out = (e_in - e_loss) * efficiency
    
    return e_out, e_in

def run_analysis():
    # Print header for the table
    print(f"{'Humidity_%':<12} {'Temp_Delta_C':<14} {'E_In_J':<10} {'E_Out_J':<10} {'Efficiency':<12} {'Ratio_Check':<12}")
    print("-" * 72)
    
    row_count = 0
    for humidity in np.arange(20, 80, 10):
        for temp in np.arange(5, 35, 5):
            e_out, e_in = simulate_energy_cycle(humidity, temp)
            eff = e_out / e_in
            status_val = e_out / (e_in + 1e-9)
            
            print(f"{humidity:<12.1f} {temp:<14.1f} {e_in:<10.2f} {e_out:<10.2f} {eff:<12.2f} {status_val:<12.2f}")
            row_count += 1
            if row_count >= 10:
                break
        if row_count >= 10:
            break

if __name__ == "__main__":
    run_analysis()

# Chemical representation (SMILES for PVDF core-shell component)
smiles_core = "C1(C2=C(C=C(C=C2)O)C=C1)O"
mol = Chem.MolFromSmiles(smiles_core)
print(f"\nMolecular Scaffold SMILES: {smiles_core} | Atoms: {mol.GetNumAtoms()}")