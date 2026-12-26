import numpy as np

def simulate_bmpi_efficiency(intensity, age_days):
    # D1: Surface Potential Model with Interface States
    # D2: Decay of phytochemical dipole efficiency over time
    # D3: Natural field-variable degradation
    
    base_efficiency = 0.22  # Standard SiC-like base
    interface_trap_density = 1e12  # Initial states per cm2
    
    # Phytochemical regeneration factor (D2)
    regeneration_rate = 0.05 * np.exp(-0.01 * age_days)
    
    # Memristive barrier modulation (D1/D3)
    barrier_mod = np.tanh(intensity * 0.01) * 0.15
    
    # Efficiency calculation (Efficiency < 95%)
    efficiency = (base_efficiency + barrier_mod + regeneration_rate) * 0.85
    
    return min(efficiency, 0.95)

def run_simulation():
    light_intensity = np.linspace(100, 1000, 10)
    for intensity in light_intensity:
        eff = simulate_bmpi_efficiency(intensity, 30)
        print(f"Intensity: {intensity:.1f} W/m2 | Efficiency: {eff:.4f}")

if __name__ == "__main__":
    run_simulation()