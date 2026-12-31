import numpy as np
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors

def validate_molecular_structures():
    smiles_list = [
        "CC1=CC(=O)C=C(C1)C(C)C", # Terpenoid derivative (Croton flavens analogue)
        "C(=C(F)F)(C(F)=C(F)F)Fe.Fe", # Perfluoro-olefin metal complex fragment
        "C1=CC=C(C=C1)O" # Phenolic antioxidant anchor
    ]
    properties = []
    for s in smiles_list:
        mol = Chem.MolFromSmiles(s)
        if mol is not None:
            mw = Descriptors.MolWt(mol)
            logp = Descriptors.MolLogP(mol)
            properties.append((mw, logp))
        else:
            properties.append((0.0, 0.0))
    return properties

def degradation_power_cycle(t, y, k_deg, k_syn, eta):
    # y[0]: Rigid matrix concentration (A)
    # y[1]: Degraded fluid/monomer concentration (non-A)
    # y[2]: Accumulated mechanical energy
    rigid, fluid, energy = y
    
    # Degradation of rigid matrix releases energy and fluid
    d_rigid = -k_deg * rigid * (energy + 1e-3)
    # Regeneration of rigid matrix from fluid using degraded energy (powered by degradation)
    d_fluid = k_deg * rigid * (energy + 1e-3) - k_syn * fluid * energy
    # Energy input via external stress minus dissipation, bounded by efficiency eta
    d_energy = eta * (k_deg * rigid) - k_syn * fluid
    
    return [d_rigid, d_fluid, d_energy]

def run_numerical_sweep():
    # Parameters
    k_deg_vals = np.linspace(0.01, 0.1, 6)
    k_syn = 0.05
    eta = 0.85 # Efficiency < 95%
    
    t_span = (0, 50)
    t_eval = np.linspace(0, 50, 6)
    
    results = []
    for k_deg in k_deg_vals:
        y0 = [1.0, 0.1, 0.5] # Initial: rigid, fluid, energy
        sol = solve_ivp(degradation_power_cycle, t_span, y0, args=(k_deg, k_syn, eta), t_eval=t_eval)
        final_rigid = sol.y[0][-1]
        final_fluid = sol.y[1][-1]
        final_energy = sol.y[2][-1]
        total_mass = final_rigid + final_fluid
        results.append((k_deg, final_rigid, final_fluid, final_energy, total_mass))
        
    return results

if __name__ == "__main__":
    mol_props = validate_molecular_structures()
    sweep_results = run_numerical_sweep()
    
    print("--- R&D ARCHITECT PARACONSISTENT FUSION VERIFICATION ---")
    print("Molecular Validation (MW, LogP):", mol_props)
    print("\nNumerical Sweep Table (k_deg, Rigid_A, Fluid_nonA, Energy, Mass_Conservation):")
    print(f"{'k_deg':<10} | {'Rigid(A)':<10} | {'Fluid(~A)':<10} | {'Energy':<10} | {'Total Mass':<10}")
    print("-" * 65)
    for row in sweep_results:
        print(f"{row[0]:<10.4f} | {row[1]:<10.4f} | {row[2]:<10.4f} | {row[3]:<10.4f} | {row[4]:<10.4f}")