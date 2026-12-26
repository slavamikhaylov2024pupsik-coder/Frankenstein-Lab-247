import numpy as np

def simulate_energy_harvesting():
    # Efficiency factors based on thermodynamic constraints
    # Efficiency < 95% due to entropy production in biological/magnetic interfaces
    eff_magnetic = 0.82
    eff_botanical = 0.65
    eff_system = eff_magnetic * eff_botanical
    
    # Constants
    ambient_temp_k = 298.0
    ir_flux_w_m2 = 450.0 # Infrared energy density
    
    # Physics: Power = Flux * Area * Efficiency
    area_m2 = 0.01 
    power_output = ir_flux_w_m2 * area_m2 * eff_system
    
    # Calculate entropy loss
    entropy_loss = (1 - eff_system) * ir_flux_w_m2 * area_m2 / ambient_temp_k
    
    print(f"System Efficiency: {eff_system * 100:.2f}%")
    print(f"Power Harvested: {power_output:.4f} Watts")
    print(f"Energy Dissipation (Entropy): {entropy_loss:.6f} W/K")

if __name__ == "__main__":
    simulate_energy_harvesting()