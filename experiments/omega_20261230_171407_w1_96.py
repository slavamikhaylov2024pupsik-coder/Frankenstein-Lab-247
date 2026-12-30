import numpy as np
from scipy.constants import e, hbar
from rdkit import Chem
from rdkit.Chem import AllChem

def validate_artifact():
    # 1. Molecular Validation (D2/D3 Interface)
    # Hexaphenylbenzene-based kagome node
    smiles = "C1=C(C2=CC=CC=C2)C(=C(C3=CC=CC=C3)C(=C1C4=CC=CC=C4)C5=CC=CC=C5)C6=CC=CC=C6"
    mol = Chem.MolFromSmiles(smiles)
    if mol:
        mw = AllChem.CalcExactMolWt(mol)
    else:
        mw = 0

    # 2. Physics Simulation: EMG to Topological Hall Conductivity (D1/D3)
    # Constants
    EMG_POWER_RANGE = np.linspace(0.1, 10.0, 6) # in mW
    PIEZO_COEFF = 0.05 # Strain per mW
    ANISOTROPY_THRESHOLD = 0.3
    
    results = []
    
    for p_emg in EMG_POWER_RANGE:
        # Strain induced by EMG
        strain = p_emg * PIEZO_COEFF
        
        # Energy conservation check (E_out < E_in)
        # Efficiency capped at 94%
        efficiency = 0.85 * (1 - np.exp(-strain))
        if efficiency > 0.94: efficiency = 0.94
        
        e_in = p_emg
        e_out = e_in * efficiency
        
        # Topological Hall Conductivity (Simulated based on spin-reorientation)
        # sigma_xy is proportional to Berry curvature induced by strain
        if strain > ANISOTROPY_THRESHOLD:
            sigma_xy = (e**2 / (2 * np.pi * hbar)) * (strain - ANISOTROPY_THRESHOLD)
        else:
            sigma_xy = 0.0
            
        results.append({
            "EMG_mW": round(p_emg, 2),
            "Strain_eps": round(strain, 4),
            "Sigma_xy_S": f"{sigma_xy:.2e}",
            "E_in_mW": round(e_in, 2),
            "E_out_mW": round(e_out, 2),
            "Efficiency": f"{efficiency*100:.1f}%"
        })
        
    # Print Table
    header = "EMG_mW | Strain | Sigma_xy (S) | E_in (mW) | E_out (mW) | Eff %"
    print(header)
    print("-" * len(header))
    for row in results:
        print(f"{row['EMG_mW']:<6} | {row['Strain_eps']:<6} | {row['Sigma_xy_S']:<12} | {row['E_in_mW']:<9} | {row['E_out_mW']:<10} | {row['Efficiency']}")

    print(f"\nMolecular Weight of Kagome Node: {mw:.2f} g/mol")

if __name__ == "__main__":
    validate_artifact()