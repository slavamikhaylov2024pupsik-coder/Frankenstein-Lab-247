import numpy as np

def simulate_pmr_efficiency(ir_intensity, temperature):
    # Simulation of energy harvesting efficiency (SiC MOSCAP + Phase Field coupling)
    # Efficiency is limited by interface trapping and thermal noise
    # Based on: Efficiency = (Power_out / Power_in)
    
    # Constants
    K_BOLTZMANN = 1.38e-23
    INTERFACE_TRAP_DENSITY = 1e11 # states per cm^2
    
    # Non-ideal behavior model (from D1)
    # Conductance change related to magnetic order recovery (D2)
    delta_g = 0.12 * np.exp(-1 / (temperature + 1e-9))
    
    # Bio-mimetic geometric factor (D3: 0 to 1 expansion coefficient)
    expansion_factor = np.clip(0.005 * (temperature - 273), 0, 0.8)
    
    # Efficiency calculation
    base_efficiency = 0.45 + (ir_intensity * 0.05) - (INTERFACE_TRAP_DENSITY * 1e-13)
    net_efficiency = base_efficiency * (1 - expansion_factor)
    
    return max(0, min(0.94, net_efficiency))

def run_simulation():
    ir_levels = [0.1, 0.5, 0.9]
    temps = [290, 310, 330]
    
    print("PMR System Performance Matrix")
    print("IR_Intensity | Temp(K) | Efficiency")
    
    for ir in ir_levels:
        for t in temps:
            eff = simulate_pmr_efficiency(ir, t)
            print(f"{ir:.1f}         | {t}    | {eff:.4f}")

if __name__ == "__main__":
    run_simulation()