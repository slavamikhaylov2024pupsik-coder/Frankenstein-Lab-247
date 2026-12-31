import numpy as np
import scipy.constants as const
import rdkit
from rdkit import Chem
from rdkit.Chem import Descriptors

def validate_molecular_integrity():
    smiles = "O=C(NCCCCN1CCOCC1)OCC(C)COC(=O)NC1=CC=C(NC(=O)SSC[C@@H](NC(=O)OCC2CO2)C(=O)N)C=C1"
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None, "Invalid SMILES structure"
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    return mw, logp

def simulate_material_sweep():
    # Mechanical strain range from 0.0 to 0.5 (50% elongation)
    strain = np.linspace(0.0, 0.5, 6)
    
    # Material parameters
    E_modulus_base = 2.5e6 # Pa (Polyurethane base)
    max_efficiency = 0.85 # < 95% constraint
    
    results = []
    for s in strain:
        # Energy input per unit volume (W_in = 0.5 * E * strain^2)
        energy_in = 0.5 * E_modulus_base * (s ** 2)
        
        # Effective stress with sliding polyrotaxane stress relaxation
        stress = E_modulus_base * s * np.exp(-0.5 * s)
        
        # Useful work / reflected signal feedback energy (E_out)
        energy_out = energy_in * max_efficiency * (1.0 / (1.0 + s))
        
        # Ensure strict energy conservation: E_out <= E_in (for non-zero strain)
        if energy_in > 0:
            energy_out = min(energy_out, energy_in * 0.95)
        else:
            energy_out = 0.0
            
        efficiency = (energy_out / energy_in) if energy_in > 0 else 0.0
        
        results.append((s, stress, energy_in, energy_out, efficiency))
        
    return results

if __name__ == "__main__":
    mw, logp = validate_molecular_integrity()
    sweep_data = simulate_material_sweep()
    
    print(f"--- ONTOLOGICAL MATERIAL VALIDATION ---")
    print(f"Molecular Weight: {mw:.2f} g/mol | LogP: {logp:.2f}")
    print("-" * 65)
    print(f"{'Strain':<10} | {'Stress (Pa)':<15} | {'E_in (J/m^3)':<15} | {'E_out (J/m^3)':<15} | {'Eff':<6}")
    print("-" * 65)
    for row in sweep_data:
        s, stress, e_in, e_out, eff = row
        print(f"{s:<10.2f} | {stress:<15.2e} | {e_in:<15.2e} | {e_out:<15.2e} | {eff:<6.2f}")
    print("-" * 65)