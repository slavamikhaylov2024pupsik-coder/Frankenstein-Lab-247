import numpy as np
from scipy.interpolate import interp1d

def simulate_cycle(steps=8):
    # Base parameters for the simulation
    base_efficiency = 88.4
    x_points = np.array([0, 3, 7])
    y_points = np.array([0.85, 0.82, 0.75])
    
    # Use scipy for degradation curve modeling
    curve = interp1d(x_points, y_points, fill_value="extrapolate")
    
    # Table Header
    header = f"{'Cycle_Step':<12} | {'Deg_Rate':<12} | {'Energy_Out':<12} | {'Integrity':<12}"
    separator = "-" * len(header)
    print(header)
    print(separator)
    
    for i in range(steps):
        # Calculate degradation rate with periodic oscillation
        deg_rate = float(curve(i)) + (np.sin(i) * 0.03)
        
        # Calculate power output (Efficiency metric)
        # Constraint: efficiency < 95%
        power_output = deg_rate * base_efficiency
        if power_output >= 95.0:
            power_output = 94.9
            
        # Calculate structural integrity
        integrity = 100 - (deg_rate * 10)
        
        # Print row
        print(f"{i:<12} | {deg_rate:<12.4f} | {power_output:<12.2f} | {integrity:<12.2f}")

if __name__ == "__main__":
    simulate_cycle()