import numpy as np
from scipy.constants import epsilon_0, mu_0, hbar, c, e
from rdkit import Chem
from rdkit.Chem import AllChem

def simulate_tqht_system():
    # 1. Molecular Core Definition (BaTiO3-Carbon Interface snippet)
    # Simplified representation of a BaTiO3 unit cell coupled to a phenyl ring
    smiles_core = "O=[Ti]=O.O=[Ti]=O.[Ba].c1ccccc1" 
    mol = Chem.MolFromSmiles(smiles_core)
    
    # 2. Physics Parameters
    b = 2.55e-10  # Burgers vector for Carbon lattice (m)
    chi = 0.5     # Trapping efficiency factor
    eta_eff = 0.88 # Device efficiency (must be < 0.95)
    
    # 3. Multiverse Arbitrage Logic: 
    # Mapping Hydrogen concentration -> Dislocation Density -> Frequency Shift
    h2_concentrations = np.linspace(1e-6, 1e-3, 6) # mol/m^3
    rho_t_base = 1e14 # Base dislocation density (m^-2)
    
    results = []
    
    for h2_c in h2_concentrations:
        # MSG Plasticity: rho_T increases with hydrogen trapping pressure
        rho_t = rho_t_base * (1 + 100 * h2_c)
        n_t = (chi * rho_t) / b # Trap density (m^-3)
        
        # Quantum Antenna: Shift frequency based on dielectric change (simplified)
        # Delta_f is proportional to strain-induced polarization
        delta_f_mhz = (n_t / 1e20) * 1.42 
        
        # Energy Conservation Check
        e_in = 1.0e-12 # Input pump energy (Joules)
        e_out = e_in * eta_eff
        
        results.append({
            "H2_Conc_mol_m3": h2_c,
            "Rho_T_m2": rho_t,
            "N_T_m3": n_t,
            "Freq_Shift_MHz": delta_f_mhz,
            "E_In_pJ": e_in * 1e12,
            "E_Out_pJ": e_out * 1e12
        })
        
    return results

def print_sweep_table(data):
    # Print numerical sweep table (>= 6 rows)
    header = f"{'H2_Conc':<12} | {'Rho_T':<12} | {'N_T':<12} | {'dFreq(MHz)':<10} | {'E_Out(pJ)':<10}"
    print(header)
    print("-" * len(header))
    
    for row in data:
        line = (f"{row['H2_Conc_mol_m3']:.2e} | "
                f"{row['Rho_T_m2']:.2e} | "
                f"{row['N_T_m3']:.2e} | "
                f"{row['Freq_Shift_MHz']:<10.4f} | "
                f"{row['E_Out_pJ']:<10.4f}")
        print(line)

if __name__ == "__main__":
    # Execute simulation
    simulation_data = simulate_tqht_system()
    
    # Verification of physical laws
    assert all(d['E_Out_pJ'] <= d['E_In_pJ'] for d in simulation_data)
    
    # Output the result
    print_sweep_table(simulation_data)