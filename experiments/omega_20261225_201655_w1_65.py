import numpy as np

def simulate_filtration_efficiency():
    # Constants
    initial_pfoa_conc = 100.0  # ppm
    flow_rate = 0.5  # m/s
    pore_surface_area = 5000.0  # m^2/g
    degradation_rate_constant = 0.082  # Efficiency factor for bio-enzymes
    
    # Energy conservation: Efficiency < 95%
    # Kinetic loss due to porous drag
    drag_coefficient = 0.15
    
    # Simulation logic
    time_steps = 10
    efficiency_curve = []
    
    current_conc = initial_pfoa_conc
    for t in range(time_steps):
        # Degrade PFOA based on surface area contact
        degradation = current_conc * degradation_rate_constant * (1 - drag_coefficient)
        current_conc -= degradation
        efficiency_curve.append(max(0, current_conc))
        
    print("Time step | PFOA Concentration (ppm)")
    for i, val in enumerate(efficiency_curve):
        print(f"{i:9d} | {val:.4f}")
        
    print("\nFinal Efficiency Metric:")
    print(f"{(initial_pfoa_conc - efficiency_curve[-1]) / initial_pfoa_conc * 100:.2f}%")

if __name__ == "__main__":
    simulate_filtration_efficiency()