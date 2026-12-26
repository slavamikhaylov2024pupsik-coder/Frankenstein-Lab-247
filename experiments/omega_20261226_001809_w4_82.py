import numpy as np

def simulate_pfas_degradation():
    # Simulation of PFAS degradation efficiency based on MOSCAP potential
    # Parameters based on energy-barrier modulation theory
    voltage_steps = np.linspace(0, 5.0, 50)
    initial_pfas = 100.0  # mg/L
    
    # Non-ideal SiC MOSCAP interface efficiency factor (max 0.95 as per constraints)
    # Energy barrier modulation: E_eff = E0 * exp(-k * V)
    k_factor = 0.4
    
    efficiency = 0.95 * (1 - np.exp(-k_factor * voltage_steps))
    final_pfas = initial_pfas * (1 - efficiency)
    
    print("PFAS Degradation Efficiency Simulation Results:")
    for v, eff, rem in zip(voltage_steps[::10], efficiency[::10], final_pfas[::10]):
        print(f"Voltage: {v:.1f}V | Degradation: {eff*100:.1f}% | Residual: {rem:.2f} mg/L")

if __name__ == "__main__":
    simulate_pfas_degradation()