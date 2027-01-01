import numpy as np
import scipy.integrate
from rdkit import Chem
from rdkit.Chem import Descriptors

def validate_molecule(smiles_str):
    mol = Chem.MolFromSmiles(smiles_str)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles_str}")
    return Descriptors.MolWt(mol)

def thermodynamic_sweep():
    temp_gradients = np.linspace(300.0, 900.0, 6)
    input_energies = np.linspace(1000.0, 6000.0, 6)
    
    results = []
    efficiency_limit = 0.94
    
    for T, E_in in zip(temp_gradients, input_energies):
        loss_factor = 0.05 + (T / 10000.0)
        eff = min(efficiency_limit, 0.98 - loss_factor)
        E_out = E_in * eff
        
        if E_out > E_in:
            E_out = E_in * 0.90
            eff = 0.90
            
        results.append((T, E_in, E_out, eff))
        
    return results

def run_numerical_integration():
    def decay(y, t):
        return -0.5 * y
    t = np.linspace(0, 10, 100)
    sol = scipy.integrate.odeint(decay, 10.0, t)
    return float(sol[-1][0])

if __name__ == "__main__":
    smiles = "CC(=O)Oc1ccccc1C(=O)O"
    mw = validate_molecule(smiles)
    print(f"Molecular Weight: {mw:.2f} g/mol")
    
    sweep_data = thermodynamic_sweep()
    
    header = f"{'Temp (K)':<12} | {'E_in (J)':<12} | {'E_out (J)':<12} | {'Efficiency':<12}"
    print("-" * len(header))
    print(header)
    print("-" * len(header))
    
    for row in sweep_data:
        print(f"{row[0]:<12.1f} | {row[1]:<12.1f} | {row[2]:<12.1f} | {row[3]:<12.4f}")
    
    print("-" * len(header))
    
    final_val = run_numerical_integration()
    print(f"Integration Terminal Value: {final_val:.4f}")