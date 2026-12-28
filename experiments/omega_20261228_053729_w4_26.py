import numpy as np
from scipy.constants import epsilon_0

def calculate_hs_bounds(v1, e1, v2, e2):
    """
    Calculates Hashin-Shtrikman bounds for a 3D composite (D3 insight).
    v1, v2: volume fractions
    e1, e2: Young's moduli (GPa)
    """
    k1, g1 = e1 / (3 * (1 - 2*0.3)), e1 / (2 * (1 + 0.3))
    k2, g2 = e2 / (3 * (1 - 2*0.3)), e2 / (2 * (1 + 0.3))
    
    upper_k = k1 + v2 / (1/(k2-k1) + 3*v1/(3*k1+4*g1))
    lower_k = k2 + v1 / (1/(k1-k2) + 3*v2/(3*k2+4*g2))
    
    return (lower_k * 3 * (1 - 2*0.3)), (upper_k * 3 * (1 - 2*0.3))

def degradation_energy_yield(fluence, efficiency=0.08):
    """
    Estimates energy harvested from neutron-induced defects (D3).
    fluence: n/cm^2
    """
    energy_ev = fluence * 50 * efficiency
    return energy_ev * 1.602e-19 # Joules per cm^3

def simulate_system():
    fluences = [10**9, 10**11, 10**13, 10**15, 10**16, 10**17]
    results = []
    
    E_diamond = 1200 # GPa (Rigid phase)
    E_fluid_base = 0.001 # GPa (Fluid phase)
    
    for f in fluences:
        energy = degradation_energy_yield(f)
        vol_fraction_solid = min(0.6, (energy / 1e-3) * 0.1) 
        
        lower_e, upper_e = calculate_hs_bounds(1-vol_fraction_solid, E_fluid_base, 
                                               vol_fraction_solid, E_diamond)
        
        # Efficiency of conversion (must be < 95%)
        system_eff = 0.94 * (1 - np.exp(-f/10**15))
        
        results.append({
            "Fluence (n/cm^2)": f"{f:.1e}",
            "Harvested Energy (J/cm^3)": f"{energy:.2e}",
            "Solid Fraction": f"{vol_fraction_solid:.4f}",
            "Lower Bound E (GPa)": round(lower_e, 4),
            "Upper Bound E (GPa)": round(upper_e, 4),
            "System Efficiency (%)": round(system_eff * 100, 2)
        })
    
    return results

if __name__ == "__main__":
    results = simulate_system()
    print("--- Technical Characteristics of Necro-Kinetic Meta-Material ---")
    header = f"{'Fluence (n/cm^2)':<18} | {'Harvested Energy':<18} | {'Solid Fraction':<16} | {'Lower Bound E':<15} | {'Upper Bound E':<15} | {'Efficiency (%)':<15}"
    print(header)
    print("-" * len(header))
    for r in results:
        print(f"{r['Fluence (n/cm^2)']:<18} | {r['Harvested Energy (J/cm^3)']:<18} | {r['Solid Fraction']:<16} | {r['Lower Bound E (GPa)']:<15} | {r['Upper Bound E (GPa)']:<15} | {r['System Efficiency (%)']:<15}")
    
    polymer_smiles = "C1=CC(=CC=C1[N+](C)(C)C)CP(=O)(O)O"
    print(f"\nMatrix Ionomer SMILES: {polymer_smiles}")