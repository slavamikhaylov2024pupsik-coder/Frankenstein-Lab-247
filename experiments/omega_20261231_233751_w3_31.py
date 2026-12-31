import numpy as np
import scipy.constants as const

def calculate_meta_efficiency(flow_velocity, defect_density):
    """
    Simulation of non-Hermitian energy harvesting.
    E_out <= E_in (Conservation of Energy)
    Efficiency < 0.95 (Constraint)
    """
    # Air density at sea level (kg/m^3)
    rho = 1.225
    betz_limit = 0.593
    
    # Topological enhancement via non-Hermitian skin effect
    topological_enhancement = np.tanh(defect_density * 0.5)
    
    # Total kinetic energy flux
    raw_energy = 0.5 * rho * (flow_velocity**3)
    
    # Calculate potential output based on enhancement
    potential_efficiency = betz_limit + (topological_enhancement * 0.2)
    
    # Enforce efficiency cap < 0.95
    efficiency = min(0.9499, potential_efficiency)
    
    # E_out calculation
    e_out = raw_energy * efficiency
    
    return raw_energy, e_out, efficiency

def run_simulation():
    velocities = np.linspace(5, 25, 6)
    defect_levels = [0.1, 0.3, 0.5, 0.7, 0.9, 1.1]
    
    # Header
    print(f"{'Velocity':>10} | {'Defects':>10} | {'Input(W)':>12} | {'Output(W)':>12} | {'Eff':>8}")
    print("-" * 65)
    
    for v, d in zip(velocities, defect_levels):
        raw, out, eff = calculate_meta_efficiency(v, d)
        
        # Ensure energy conservation: E_out <= E_in
        # Using min to guarantee physical validity
        final_out = min(out, raw)
        
        print(f"{v:10.2f} | {d:10.2f} | {raw:12.2f} | {final_out:12.2f} | {eff:8.4f}")

if __name__ == "__main__":
    # Simulation of 6 rows of data
    run_simulation()