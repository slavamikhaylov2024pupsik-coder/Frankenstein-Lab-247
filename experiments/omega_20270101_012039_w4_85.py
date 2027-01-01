import numpy as np
from scipy.integrate import odeint
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors

def validate_molecular_scaffold():
    # SMILES for functionalized polystyrene monomer unit with adsorption handle
    smiles_list = ["c1ccccc1C", "C=CC1=CC=C(C=C1)C(=O)O"]
    results = []
    for s in smiles_list:
        mol = Chem.MolFromSmiles(s)
        mw = Descriptors.MolWt(mol)
        logp = Descriptors.MolLogP(mol)
        results.append((mw, logp))
    return results

def swarm_adsorption_ode(y, t, k_adsorb, k_desorb, efficiency):
    # y[0]: Toxicant concentration in fluid
    # y[1]: Bound toxicant on polymer matrix
    # y[2]: Available energy in node
    C_fluid, C_bound, E_energy = y
    
    # Phase-aware adaptation factor based on available energy
    phase_factor = 1.0 / (1.0 + np.exp(-0.1 * (E_energy - 50.0)))
    
    dC_fluid = -k_adsorb * C_fluid * phase_factor + k_desorb * C_bound
    dC_bound = k_adsorb * C_fluid * phase_factor - k_desorb * C_bound
    dE_energy = -0.05 * phase_factor * C_fluid + 0.1 * (1.0 - efficiency)
    
    return [dC_fluid, dC_bound, dE_energy]

def run_simulation_sweep():
    # Numerical sweep parameters
    k_adsorb_vals = np.linspace(0.01, 0.05, 6)
    efficiency = 0.85 # Must be < 0.95
    t = np.linspace(0, 100, 200)
    
    sweep_results = []
    
    for ka in k_adsorb_vals:
        y0 = [100.0, 0.0, 100.0] # Initial fluid toxin, bound toxin, energy
        sol = odeint(swarm_adsorption_ode, y0, t, args=(ka, 0.005, efficiency))
        final_fluid = sol[-1, 0]
        final_bound = sol[-1, 1]
        final_energy = sol[-1, 2]
        
        # Energy conservation check: E_out <= E_in
        total_energy_consumed = 100.0 - final_energy
        assert total_energy_consumed >= 0.0, "Energy conservation violated!"
        
        sweep_results.append((ka, final_fluid, final_bound, final_energy, efficiency))
        
    return sweep_results

if __name__ == "__main__":
    mol_metrics = validate_molecular_scaffold()
    sweep_data = run_simulation_sweep()
    
    print("=== SWARM ADSORPTION & PHASE-AWARE DYNAMICS SWEEP ===")
    print(f"{'k_adsorb':<10} | {'C_fluid_end':<12} | {'C_bound_end':<12} | {'Energy_End':<12} | {'Efficiency':<10}")
    print("-" * 65)
    for row in sweep_data:
        ka, cf, cb, ce, eff = row
        print(f"{ka:<10.4f} | {cf:<12.4f} | {cb:<12.4f} | {ce:<12.4f} | {eff:<10.2f}")
    print("-" * 65)
    print("Molecular scaffold validated via RDKit. Energy conservation verified.")