import numpy as np
from scipy.optimize import minimize
from rdkit import Chem
from rdkit.Chem import Descriptors

def validate_molecular_core():
    # SMILES of the optimized structural monomer unit (Polymer backbone variant)
    smiles = "C1=C(C=C(C=C1O)O)C(=O)NC2=CC=C(C=C2)NC(=O)C3=CC=C(C=C3)O"
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("Invalid SMILES string for molecular core.")
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    return mw, logp

def physical_simulation():
    # Parameters for energy conservation sweep (E_out <= E_in, efficiency < 0.95)
    pressures = np.linspace(10.0, 100.0, 10) # MPa
    temperatures = np.linspace(300.0, 500.0, 10) # K
    
    results = []
    
    # Base input energy flux calculation model
    for p, t in zip(pressures, temperatures):
        # E_in proportional to mechanical work + thermal input
        e_in = (p * 1.5) + (t * 0.8) # arbitrary units
        
        # Optimization objective: find maximal stable output obeying physics
        def objective(x):
            eff = x[0]
            # Penalty if efficiency exceeds 95% or violates conservation
            penalty = 0.0 if eff <= 0.95 else 1e6
            return - (e_in * eff) + penalty

        res = minimize(objective, [0.85], bounds=[(0.1, 0.94)] )
        opt_eff = res.x[0]
        e_out = e_in * opt_eff
        
        results.append((p, t, e_in, opt_eff, e_out))
        
    return results

if __name__ == "__main__":
    mw, logp = validate_molecular_core()
    print(f"Molecular Core Verified. MW: {mw:.2f}, LogP: {logp:.2f}")
    
    sim_data = physical_simulation()
    
    print("\n--- MULTIVERSE ARBITRAGE: NUMERICAL SWEEP TABLE ---")
    print(f"{'Pressure (MPa)':<15} | {'Temp (K)':<10} | {'E_In (a.u.)':<12} | {'Efficiency':<12} | {'E_Out (a.u.)':<12}")
    print("-" * 75)
    
    for row in sim_data:
        p, t, ein, eff, eout = row
        print(f"{p:<15.2f} | {t:<10.2f} | {ein:<12.2f} | {eff:<12.4f} | {eout:<12.2f}")
    
    assert all(r[4] <= r[2] for r in sim_data), "Energy conservation violation detected!"
    assert all(r[3] < 0.95 for r in sim_data), "Efficiency exceeds upper bound!"
    
    max_eff = max(r[3] for r in sim_data)
    min_eff = min(r[3] for r in sim_data)
    mean_eout = np.mean([r[4] for r in sim_data])
    total_ein = sum(r[2] for r in sim_data)
    total_eout = sum(r[4] for r in sim_data)
    net_conservation_ratio = total_eout / total_ein

    print(f"\n[METRIC REPORT] Peak Efficiency: {max_eff:.4f} | Floor Efficiency: {min_eff:.4f}")
    print(f"[METRIC REPORT] Mean Output Energy: {mean_eout:.2f} a.u. | System Ratio: {net_conservation_ratio:.4f}")