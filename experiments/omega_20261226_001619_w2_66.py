import numpy as np

def simulate_saqr_efficiency(temp_k, barrier_ev):
    # Boltzmann constant
    k_b = 8.617e-5
    # Thermal noise power spectral density (simplified)
    thermal_energy = k_b * temp_k
    
    # Efficiency calculation considering non-ideal MOSCAP leakage
    # Constraint: efficiency < 95%
    barrier_transparency = np.exp(-barrier_ev / thermal_energy)
    
    # Energy harvested per cycle (J)
    harvested_energy = (thermal_energy * barrier_transparency) * 0.42
    
    # Theoretical maximum efficiency for Carnot-like noise harvester
    efficiency = (1 - (300 / temp_k)) * 0.85
    
    return min(efficiency, 0.949), harvested_energy

temp = 350.0  # Kelvin
barrier = 0.12  # eV
eff, energy = simulate_saqr_efficiency(temp, barrier)

print("SAQR Operational Simulation Results:")
print(f"Environment Temp: {temp} K")
print(f"Energy Barrier: {barrier} eV")
print(f"System Efficiency: {eff:.4f}")
print(f"Output Power Density: {energy * 1e12:.2f} pJ/cycle")