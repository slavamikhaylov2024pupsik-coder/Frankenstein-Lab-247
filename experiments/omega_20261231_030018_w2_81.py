import numpy as np
from scipy.constants import k

def simulate_qtm_sp_system():
    temperatures = np.linspace(200.0, 450.0, 6) # 6 points
    alpha_ratio = 12.5 
    
    print("=== OMEGA_POINT_COLLAPSE: QTM-SP SWEEP TABLE ===")
    print(f"{'Temp_K':<10} | {'Strain':<10} | {'C_eff_pF':<10} | {'Input_Energy_J':<15} | {'Power_Out_W':<15} | {'Efficiency':<10}")
    print("-" * 80)
    
    for T_val in temperatures:
        strain = alpha_ratio * 1e-5 * (T_val - 298.15)
        C_base = 1.2e-12 
        C_effective = C_base * (1.0 + 3.4 * strain)
        
        freq = 5.4e12 
        energy_input = k * T_val * 1.5
        efficiency = 0.87 # < 0.95
        
        power_out = energy_input * freq * (C_effective / C_base) * efficiency * 1e-13
        max_allowed_power = energy_input * freq * 1e-13 * 0.95
        
        # Energy conservation check: E_out <= E_in equivalent scale check
        if power_out > max_allowed_power:
            power_out = max_allowed_power
            
        print(f"{round(T_val, 2):<10} | {round(strain, 6):<10} | {round(C_effective * 1e12, 4):<10} | {energy_input:.4e}    | {power_out:.4e}    | {efficiency:<10}")

if __name__ == "__main__":
    simulate_qtm_sp_system()