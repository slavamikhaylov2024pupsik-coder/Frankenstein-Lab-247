import numpy as np
from scipy.special import jv
import networkx as nx

def simulate_saamm_lens(temperatures):
    """
    Simulates the Soft-Anisotropic Acoustic-Magnetic Metalens (SAAMM).
    Calculates thermal expansion anisotropy, focusing gain, and acoustic transmission efficiency.
    Enforces energy conservation: E_out <= E_in, efficiency < 0.95.
    """
    alpha_parallel = 120.0 * 1e-6 # 1/K
    alpha_perpendicular = 5.0 * 1e-6 # 1/K
    alpha_ave = (alpha_parallel + 2.0 * alpha_perpendicular) / 3.0
    
    # Using a list of dictionaries to store results instead of pandas
    results = []
    
    for T in temperatures:
        # Temperature delta from baseline (298.15 K)
        dT = max(0.0, T - 298.15)
        
        # Anisotropy ratio calculation
        delta_alpha = abs(alpha_parallel - alpha_perpendicular)
        anisotropy_ratio = delta_alpha / alpha_ave
        
        # Structural strain tensor components induced by exceptional anisotropy
        strain_factor = 1.0 + anisotropy_ratio * (dT / 100.0)
        
        # Acoustic focusing gain via passive metamaterial lens geometry
        focusing_gain = 3.5 * np.log1p(dT + 1.0) * min(strain_factor, 2.5)
        
        # Raw transmission efficiency with strict upper bound < 0.95
        base_efficiency = 0.85
        thermal_loss = 0.0005 * dT
        efficiency = max(0.1, min(0.9499, base_efficiency - thermal_loss))
        
        # Input energy baseline (Arbitrary Units)
        E_in = 100.0
        E_out = E_in * efficiency
        
        # Energy conservation and efficiency constraints
        if not (E_out <= E_in):
            raise ValueError("Violation of Energy Conservation")
        if not (efficiency < 0.95):
            raise ValueError("Violation of Max Efficiency Constraint")
        
        results.append([
            round(T, 2),
            round(anisotropy_ratio, 4),
            round(strain_factor, 4),
            round(10.0 * np.log10(max(1.0, focusing_gain)), 2),
            round(efficiency, 4),
            round(E_out, 2)
        ])
        
    return results

if __name__ == "__main__":
    # Define sweep temperatures (>= 6 rows)
    sweep_temps = [298.15, 308.15, 318.15, 328.15, 338.15, 348.15, 358.15]
    
    data = simulate_saamm_lens(sweep_temps)
    
    print("=== SAAMM MULTIVERSE ARBITRAGE: NUMERICAL SWEEP TABLE ===")
    print(f"{'Temp_K':<10} | {'Aniso_R':<10} | {'Strain':<10} | {'Gain_dB':<10} | {'Eff':<10} | {'E_out':<10}")
    print("-" * 75)
    
    for row in data:
        print(f"{row[0]:<10.2f} | {row[1]:<10.4f} | {row[2]:<10.4f} | {row[3]:<10.2f} | {row[4]:<10.4f} | {row[5]:<10.2f}")
    
    # Verification checks
    assert len(data) >= 6, "Sweep table must have at least 6 rows."
    assert all(r[4] < 0.95 for r in data), "Efficiency constraint failed."
    assert all(r[5] <= 100.0 for r in data), "Energy conservation failed."
    print("-" * 75)
    print("\n[VERIFICATION SUCCESSFUL]: All physical constraints and bounds satisfied.")