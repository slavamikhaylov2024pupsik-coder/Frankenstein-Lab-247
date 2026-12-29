import numpy as np
from scipy.constants import Boltzmann as k_B, e as q_e
from scipy.optimize import minimize

def simulate_hybrid_system():
    """
    Simulates a Ferroelectric Supramolecular Ion Pump (FE-SIP).
    Models the trade-off between rigidity (ferroelectric order) and 
    fluidity (ionic flux) driven by solar thermal input.
    """
    
    # Parameters based on D1 (BaTiO3/Li-electrolytes) and D2 (Hydrogels)
    temp_range = np.linspace(293, 353, 10)  # Temperature sweep 20C to 80C
    solar_intensity = np.linspace(500, 1000, 10)  # W/m^2
    
    # Constants
    activation_energy_rigid = 0.5  # eV
    activation_energy_fluid = 0.15 # eV
    phonon_coupling_factor = 0.05  # D1: mixing dark/bright excitons
    
    results = []

    for T in temp_range:
        for I_sol in solar_intensity:
            # D2: Solar thermal moisture transfer efficiency
            # Efficiency of converting solar energy to phonon-driven fluidity
            eta_thermal = (I_sol / 1000) * (1 - (T - 293)/373)
            
            # Transition probability between rigid (A) and fluid (non-A)
            # Modulated by coherent phonon-exciton mixing (D1 logic)
            p_fluid = 1 / (1 + np.exp(-(eta_thermal - 0.5) / phonon_coupling_factor))
            
            # Effective ionic conductivity (Arrhenius-like)
            cond_rigid = np.exp(-activation_energy_rigid / (k_B/q_e * T))
            cond_fluid = np.exp(-activation_energy_fluid / (k_B/q_e * T))
            
            total_conductivity = (1 - p_fluid) * cond_rigid + p_fluid * cond_fluid
            
            # Energy balance (E_out = Work done by ion transport)
            # Energy conservation check: Work_out < Solar_in
            ion_flux = total_conductivity * (I_sol * 0.01) # Simplified flux relation
            work_out = ion_flux * 0.5 # Joules equivalent
            efficiency = (work_out / I_sol) * 100
            
            # Constraints: efficiency < 95%
            if efficiency > 95:
                efficiency = 95.0
                
            results.append({
                "Temp_K": round(T, 2),
                "Solar_W_m2": round(I_sol, 2),
                "Fluidity_Ratio": round(p_fluid, 4),
                "Cond_S_m": f"{total_conductivity:.2e}",
                "Efficiency_Pct": round(efficiency, 2)
            })

    # Print numerical sweep table (>= 6 rows)
    print(f"{'Temp(K)':<10} | {'Solar':<10} | {'Fluidity':<10} | {'Cond(S/m)':<12} | {'Eff(%)':<8}")
    print("-" * 60)
    for r in results[::15]: # Sampling for display
        print(f"{r['Temp_K']:<10} | {r['Solar_W_m2']:<10} | {r['Fluidity_Ratio']:<10} | {r['Cond_S_m']:<12} | {r['Efficiency_Pct']:<8}")

    return results

if __name__ == "__main__":
    # Validation of the paraconsistent model
    data = simulate_hybrid_system()
    
    # Basic verification of energy conservation
    effs = [d['Efficiency_Pct'] for d in data]
    assert max(effs) < 95.0, "Second law violation: Efficiency too high"
    assert min(effs) >= 0, "Physical impossibility: Negative efficiency"
    
    # Molecule structure (SMILES) for the supramolecular matrix (D2)
    # Azobenzene-bis-urea for light/heat sensitive viscoelasticity
    supramolecular_smiles = "O=C(NC1=CC=C(N=NC2=CC=C(NC(=O)NCCCCCC)C=C2)C=C1)NCCCCCC"
    print(f"\nTarget Supramolecular Matrix (SMILES): {supramolecular_smiles}")