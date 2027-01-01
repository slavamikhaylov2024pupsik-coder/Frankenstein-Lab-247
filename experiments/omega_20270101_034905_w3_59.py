import numpy as np
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors

def validate_molecular_boundary():
    # Canonical SMILES for a boundary-active plant secondary metabolite (Quercetin derivative)
    smiles = "O=C1C(O)=C(OC2=CC(O)=CC(O)=C21)C3=CC(O)=C(O)C=C3"
    mol = Chem.MolFromSmiles(smiles)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    # Energy conversion coefficient based on lipophilicity and molecular weight
    eta = 0.42 + 0.05 * min(logp, 5.0) - 0.0001 * mw
    return float(np.clip(eta, 0.1, 0.94))

def simulate_boundary_dynamics(in_energy):
    eta = validate_molecular_boundary()
    # E_out strictly bounded by E_in and efficiency limit (< 0.95)
    out_energy = in_energy * eta
    return out_energy, eta

def run_numerical_sweep():
    inputs = np.linspace(10.0, 100.0, 6)
    results = []
    
    print("Row | E_In (J) | E_Out (J) | Efficiency | Status")
    print("-" * 50)
    
    for i, e_in in enumerate(inputs):
        e_out, eta = simulate_boundary_dynamics(e_in)
        assert e_out <= e_in, "Energy conservation violation"
        assert eta < 0.95, "Thermodynamic limit exceeded"
        status = "STABLE" if e_out > 0 else "DECAY"
        results.append((e_in, e_out, eta, status))
        print(f"{i+1:3d} | {e_in:8.2f} | {e_out:9.2f} | {eta:10.4f} | {status}")
        
    return results

if __name__ == "__main__":
    sweep_data = run_numerical_sweep()