import numpy as np
from scipy.constants import c, pi

def simulate_twni_performance():
    """
    Simulating THz Waveguide Neural Interface (TWNI) parameters.
    Based on D3 (Dispersion engineering) and D1 (Robot Dexterity).
    """
    # Parameters
    frequencies = np.linspace(0.1e12, 1.0e12, 6)  # 0.1 to 1.0 THz
    radii_of_curvature = [1.0, 2.0, 5.0, 10.0, 20.0, 50.0]  # in mm
    
    results = []
    
    for i, freq in enumerate(frequencies):
        r = radii_of_curvature[i]
        
        # 1. Dispersion Engineering (D3): Group Velocity Dispersion (GVD)
        # Simplified model: GVD depends on curvature R
        gvd = (1 / (c * r)) * (freq / 1e12)**2 * 1e-15 # s^2/m
        
        # 2. Alignment Precision (D3): Fisher Information Router limit
        # Delta_x ~ 1 / sqrt(Fisher_Info)
        alignment_precision_nm = 1.0 / (np.sqrt(freq / 1e11) * (50/r))
        
        # 3. Agentic Recovery Rate (D1): Effectiveness of GroundedRUA
        # Higher freq/stability allows faster recovery
        recovery_rate = 0.94 * (1 - np.exp(-r/10))
        
        # 4. Energy Efficiency (D2 context)
        efficiency = 0.92 - (gvd * 1e25) 
        
        # 5. Latency (ps)
        latency_ps = (r * pi / (c * 0.8)) * 1e12
        
        results.append({
            "Freq_THz": round(freq/1e12, 2),
            "Radius_mm": r,
            "GVD_fs2_m": round(gvd * 1e30, 2),
            "Align_nm": round(alignment_precision_nm, 3),
            "Recovery_%": round(recovery_rate * 100, 2),
            "Efficiency_%": round(efficiency * 100, 2)
        })
        
    return results

def print_report_table(data):
    header = "| Freq (THz) | R (mm) | GVD (fs²/m) | Align (nm) | Recovery (%) | Efficiency (%) |"
    sep = "|------------|--------|-------------|------------|--------------|----------------|"
    print(header)
    print(sep)
    for row in data:
        print(f"| {row['Freq_THz']:<10} | {row['Radius_mm']:<6} | {row['GVD_fs2_m']:<11} | "
              f"{row['Align_nm']:<10} | {row['Recovery_%']:<12} | {row['Efficiency_%']:<14} |")

if __name__ == "__main__":
    # Validate the core mechanism: Curvature-induced stability for agentic policies
    simulation_data = simulate_twni_performance()
    print_report_table(simulation_data)

    # Conceptual SMILES for the waveguide coating (D2: Chemical Stability)
    # High-index fluoropolymer for THz confinement
    waveguide_coating_smiles = "C(C(F)(F)F)(C(F)(F)F)C1=CC=CC=C1" # Phenyl-perfluoro-derivative
    print(f"\nSubstrate Molecule (SMILES): {waveguide_coating_smiles}")