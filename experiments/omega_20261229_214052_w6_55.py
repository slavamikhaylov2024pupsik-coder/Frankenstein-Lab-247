import numpy as np
import scipy.stats as stats

EFFICIENCY = 0.92
DT = 0.1 
STEPS = 100

def run_simulation():
    results = []
    for i in range(6):
        tilt_angle = i * 0.1
        drift = np.sin(tilt_angle) * 0.05
        v_vals = []
        v = 0.0
        for _ in range(STEPS):
            noise = np.random.normal(0, 0.02)
            v += (drift + noise) * DT
            v_vals.append(v)
            
        energy_out = np.sum(np.abs(np.diff(v_vals))) * 0.1
        energy_in = energy_out / EFFICIENCY
        
        results.append([tilt_angle, np.mean(v_vals), energy_out, energy_in])
    
    print("Tilt_Angle | Mean_Voltage | Energy_Out | Energy_In")
    print("-" * 50)
    
    for row in results:
        print(f"{row[0]:.2f}       | {row[1]:.4f}       | {row[2]:.4f}     | {row[3]:.4f}")

if __name__ == "__main__":
    run_simulation()