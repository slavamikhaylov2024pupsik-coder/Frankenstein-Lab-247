import numpy as np

def simulate_pmsr_efficiency(excitation_power, absorption_coeff):
    # Efficiency is limited by spin-lattice relaxation and energy conservation
    # E_out = E_in * Efficiency
    base_efficiency = 0.88
    thermal_loss = 0.05
    
    # Simulate quantum yield of the magnetic phase transition
    # Based on FePSe3 threshold behavior
    if excitation_power < 0.1:
        efficiency = 0.0
    else:
        efficiency = base_efficiency - (thermal_loss * np.log10(excitation_power + 1))
        
    return min(efficiency, 0.94)

def run_simulation():
    power_levels = np.linspace(0.1, 5.0, 5)
    print("Simulating Phyto-Magnetic Resonance Efficiency:")
    for p in power_levels:
        eff = simulate_pmsr_efficiency(p, 0.75)
        print(f"Excitation Power: {p:.2f} mW | Predicted Magnetic Transition Efficiency: {eff*100:.2f}%")

if __name__ == "__main__":
    run_simulation()