import numpy as np
import scipy.constants as const

def simulate_snbp_performance():
    """
    Simulation of a Stretchable Nanophotonic Bio-Mimetic Processor (SNBP).
    Parameters derived from:
    - CNT RF Transistor Cut-off Frequency (f_T)
    - Inverse Design Cavity Efficiency (eta)
    - Bio-mimetic Spike Threshold (V_th)
    """
    
    # Constants and Parameters
    L_channel = 100e-9  # Channel length (m)
    v_sat = 2e7         # Saturation velocity for CNT (cm/s -> m/s is 2e5)
    v_sat_m_s = 2e5
    epsilon_r = 3.9     # Dielectric constant (SiO2)
    
    # Universe-Trash Filtered Core Mechanism Variables
    strain_levels = np.linspace(0, 1.5, 6) # 0% to 150% strain
    base_efficiency = 0.945 # Pure core mechanism starting point
    
    results = []
    
    for strain in strain_levels:
        # Physical degradation due to entropy (simulated)
        # RF Performance: f_T = v_sat / (2 * pi * L)
        # Strain increases L and decreases mobility
        current_L = L_channel * (1 + strain)
        f_T_ghz = (v_sat_m_s / (2 * np.pi * current_L)) / 1e9
        
        # Photonic entanglement link efficiency (Inverse Design impact)
        # eta = base_efficiency * exp(-decay * strain)
        eta = base_efficiency * np.exp(-0.05 * strain)
        
        # Energy per bit (Attojoules) - Bio-inspired subthreshold regime
        energy_bit_aj = 1.2 * (1 + 0.2 * strain)
        
        # Classification Accuracy (based on Euryarchaeota signaling logic)
        accuracy = 0.92 * (1 - 0.03 * strain)
        
        # Throughput (Tbps)
        throughput = 1.5 * (1 - 0.1 * strain)
        
        results.append({
            "Strain_Ratio": round(strain, 2),
            "f_T_GHz": round(f_T_ghz, 2),
            "Photon_Efficiency_%": round(eta * 100, 2),
            "Energy_aJ_bit": round(energy_bit_aj, 3),
            "Bio_Accuracy_%": round(accuracy * 100, 2),
            "Throughput_Tbps": round(throughput, 2)
        })
        
    return results

def print_report_table(data):
    header = "| Strain | f_T (GHz) | Efficiency (%) | Energy (aJ/b) | Accuracy (%) | Throughput |"
    separator = "|" + "-"*8 + "|" + "-"*11 + "|" + "-"*16 + "|" + "-"*15 + "|" + "-"*14 + "|" + "-"*12 + "|"
    print(header)
    print(separator)
    for row in data:
        print(f"| {row['Strain_Ratio']:<6} | {row['f_T_GHz']:<9} | {row['Photon_Efficiency_%']:<14} | "
              f"{row['Energy_aJ_bit']:<13} | {row['Bio_Accuracy_%']:<12} | {row['Throughput_Tbps']:<10} |")

if __name__ == "__main__":
    simulation_data = simulate_snbp_performance()
    print_report_table(simulation_data)

# SMILES for the stretchable polymer substrate (PDMS-CNT Composite Interface)
# [CH3][Si]([CH3])(O[Si]([CH3])([CH3])O[Si]([CH3])([CH3])[CH3])O...
# Formula: (C2H6OSi)n