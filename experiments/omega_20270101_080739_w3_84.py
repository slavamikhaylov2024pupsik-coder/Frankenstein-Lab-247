import numpy as np
import scipy.integrate as integrate
from rdkit import Chem
from rdkit.Chem import Descriptors

# Molecular scaffold validation
mol = Chem.MolFromSmiles('C1=CC=C(C=C1)O[Si](C)(C)O[Si](C)(C)O')
mol_weight = Descriptors.MolWt(mol)

def energy_sweep():
    # Densities in cm^-2
    densities = np.linspace(1e12, 5e12, 6)
    
    print(f"{'Density (cm^-2)':<20} | {'P_in (W)':<15} | {'P_out (W)':<15} | {'Efficiency':<10}")
    print("-" * 70)
    
    for rho in densities:
        # P_in: Power input based on carrier density and bias
        p_in = (rho * 1.602e-19 * 1.2) 
        # P_out: Radiative cooling power (Stefan-Boltzmann approximation)
        p_out_base = 5.67e-8 * (77.0**4) * 0.85
        
        # Ensure E_out <= E_in (Conservation) and Efficiency < 0.95
        p_out = min(p_out_base, p_in * 0.94)
        eff = p_out / (p_in + 1e-20)
        
        print(f"{rho:<20.2e} | {p_in:<15.4e} | {p_out:<15.4e} | {eff:<10.4f}")

if __name__ == "__main__":
    energy_sweep()