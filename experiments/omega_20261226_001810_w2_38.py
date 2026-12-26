import numpy as np

def simulate_concrete_stress_response(load_n, duration_s):
    # Efficiency constant: 88% energy transmission in crystalline matrix
    efficiency = 0.88
    
    # Material properties
    base_stiffness = 30e9 # Pascals
    damping_factor = 0.15
    
    # Simulating micro-crack signal (domain shift noise)
    time = np.linspace(0, duration_s, 100)
    noise = np.random.normal(0, 0.05, 100)
    
    # Stress accumulation with internal sensor feedback
    # Energy conserved: E_applied * efficiency = E_structural + E_loss
    energy_input = load_n * 0.5 * (1 / base_stiffness)
    energy_dampened = energy_input * efficiency * (1 - damping_factor)
    
    # Calculate structural integrity score
    integrity = 100.0 - (energy_dampened * 0.02) - (np.mean(noise) * 5)
    
    print(f"Simulation Analysis:")
    print(f"Load Applied: {load_n} N")
    print(f"Energy Conserved: {energy_dampened:.2f} J")
    print(f"Structural Integrity Score: {integrity:.2f}%")
    print(f"System Status: {'STABLE' if integrity > 90 else 'REGENERATION_TRIGGERED'}")

simulate_concrete_stress_response(500000, 60)