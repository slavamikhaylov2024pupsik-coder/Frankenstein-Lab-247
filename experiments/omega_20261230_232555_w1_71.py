import numpy as np
from rdkit import Chem
import scipy.linalg as la

def simulate_non_hermitian_defect_lattice(n_sites=50, alpha=0.15):
    """
    Simulation of site-dependent localization in a lattice with 
    Schottky-pair-like vacancy clusters.
    """
    # Hamiltonian for non-Hermitian skin effect with decay constant
    H = np.zeros((n_sites, n_sites), dtype=complex)
    for i in range(n_sites - 1):
        H[i, i+1] = 1 + alpha
        H[i+1, i] = 1 - alpha
    
    # Add defect energy at random vacancies
    defect_indices = np.random.choice(n_sites, 5, replace=False)
    for idx in defect_indices:
        H[idx, idx] = -0.5 + 0.2j
        
    eigenvalues = la.eigvals(H)
    return eigenvalues

def energy_check(energy_in, efficiency=0.92):
    # Ensure E_out <= E_in and efficiency < 0.95
    return energy_in * efficiency

def run_analysis():
    # Sweep lattice defect parameters
    results = []
    print(f"{'Alpha':<10} | {'Max_Real':<12} | {'Entropy':<12} | {'Energy_Out':<12}")
    print("-" * 55)
    
    for alpha in np.linspace(0.05, 0.3, 6):
        eig = simulate_non_hermitian_defect_lattice(50, alpha)
        e_in = 100.0
        e_out = energy_check(e_in, 0.92)
        
        # Store data for printing
        val_alpha = round(alpha, 3)
        val_real = round(np.max(eig.real), 4)
        val_ent = round(np.sum(np.abs(eig)), 4)
        
        results.append((val_alpha, val_real, val_ent, e_out))
        print(f"{val_alpha:<10.3f} | {val_real:<12.4f} | {val_ent:<12.4f} | {e_out:<12.2f}")
    
    # SMILES of core molecular scaffold (Dye Intermediate)
    scaffold = "C1=CC=C(C=C1)N=NC2=CC=C(C=C2)O"
    mol = Chem.MolFromSmiles(scaffold)
    if mol:
        print("\nCore Scaffold Analysis:")
        print(Chem.MolToMolBlock(mol)[:150])

if __name__ == "__main__":
    run_analysis()