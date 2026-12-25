import numpy as np

def simulate_morphing_skin(light_intensity, velocity):
    # Coefficients based on bio-mimicry of Cheiridopsis response
    # Efficiency is limited by osmotic pressure conversion (theoretical max ~80%)
    
    # Constants
    k_osmotic = 0.45
    drag_coeff_base = 0.35
    
    # Simulation of state transition (0 to 1)
    # Energy conversion: Light (J) -> Geometric deformation (m)
    deformation = k_osmotic * np.log1p(light_intensity) 
    
    # Calculate energy expenditure (J/s)
    energy_consumed = deformation * velocity * 0.85
    
    # Aerodynamic efficiency gain
    drag_reduction = (deformation * 0.4) 
    final_drag = max(0.05, drag_coeff_base - drag_reduction)
    
    return final_drag, energy_consumed

def run_test_cycle():
    velocities = [10, 20, 30, 40]
    light = 500 # lux
    
    print("Simulated Performance Metrics:")
    for v in velocities:
        drag, energy = simulate_morphing_skin(light, v)
        print(f"Velocity: {v} m/s | Drag Coeff: {drag:.4f} | Power Loss: {energy:.2f} W")

if __name__ == "__main__":
    run_test_cycle()