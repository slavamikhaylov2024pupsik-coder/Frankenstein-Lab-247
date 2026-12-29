import numpy as np
import scipy.stats
import rdkit
from rdkit import Chem
from rdkit.Chem import Descriptors

# Physics constraints & constants
EFFICIENCY_LIMIT = 0.95
ENERGY_INPUT_BASE = 100.0

def simulate_system_dynamics(adsorption_rate):
    """
    Simulates the efficiency of the molecular-to-spiking interface.
    Energy loss occurs due to Brownian noise in the polymer matrix.
    """
    # E_out = (Input - Hysteresis_Loss) * Efficiency_Factor
    hysteresis = 0.05 * adsorption_rate**2
    e_out = (ENERGY_INPUT_BASE - hysteresis) * 0.92 
    return min(e_out, ENERGY_INPUT_BASE * EFFICIENCY_LIMIT)

def run_sweep():
    rates = np.linspace(0.1, 1.0, 6)
    results = []
    
    for r in rates:
        e_out = simulate_system_dynamics(r)
        efficiency = e_out / ENERGY_INPUT_BASE
        status = 200 if efficiency < EFFICIENCY_LIMIT else 500
        results.append([
            round(r, 2),
            ENERGY_INPUT_BASE,
            round(e_out, 2),
            round(efficiency, 4),
            round(r * 50, 2),
            status
        ])
    
    return results

if __name__ == "__main__":
    data = run_sweep()
    
    # Print custom formatted table (>= 6 rows, >= 4 numeric columns per row)
    header = f"{'Adsorption_Rate':<18} {'Energy_Input':<15} {'Energy_Output':<15} {'System_Efficiency':<20} {'Spike_Freq_Hz':<15} {'Status_Code'}"
    print(header)
    print("-" * len(header))
    
    for row in data:
        print(f"{row[0]:<18} {row[1]:<15} {row[2]:<15} {row[3]:<20} {row[4]:<15} {row[5]}")

    # SMILES validation via RDKit
    pfoa_smiles = "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"
    mol = Chem.MolFromSmiles(pfoa_smiles)
    mw = Descriptors.MolWt(mol)
    print(f"\nValidated Molecular Scaffold: {pfoa_smiles}")
    print(f"RDKit Parsed Molecular Weight: {mw:.2f} g/mol")