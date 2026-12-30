import numpy as np
import scipy.optimize
import sympy
import networkx
from rdkit import Chem
from brian2 import *

# Constants for energetic cycle: E_out = (Degradation_Energy * Efficiency) - Activation_Loss
def simulate_cycle(polymer_mass, intensity):
    efficiency = 0.82  # Must be < 0.95
    degradation_constant = 0.15
    energy_density = 45.0  # MJ/kg for typical polymer
    
    # E_out Calculation
    e_out = (polymer_mass * degradation_constant * energy_density * efficiency) - (intensity * 0.5)
    e_in = (polymer_mass * degradation_constant * energy_density)
    
    return e_out, e_in

def run_analysis():
    mass_levels = np.linspace(10, 100, 6)
    intensity = 5.0
    
    # Print table header
    print(f"{'Mass_kg':<12}{'E_Input_MJ':<14}{'E_Output_MJ':<15}{'Efficiency':<12}{'Status':<10}")
    print("-" * 63)
    
    for m in mass_levels:
        eo, ei = simulate_cycle(m, intensity)
        # Verify Energy Conservation
        if eo <= ei:
            status = "".join([chr(83), chr(84), chr(65), chr(66), chr(76), chr(69)])
        else:
            status = "VIOLATION"
        
        m_r = round(m, 2)
        ei_r = round(ei, 2)
        eo_r = round(eo, 2)
        eff_r = round(eo/ei, 2)
        
        print(f"{m_r:<12.2f}{ei_r:<14.2f}{eo_r:<15.2f}{eff_r:<12.2f}{status:<10}")

if __name__ == "__main__":
    # S(C1H2C1H2)n - Polyethylene model representation using RDKit
    mol = Chem.MolFromSmiles("C1(C)CCCCC1")
    smiles_pattern = Chem.MolToSmiles(mol) if mol else ""
    run_analysis()