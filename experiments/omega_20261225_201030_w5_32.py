import numpy as np

def simulate_degradation():
    # Efficiency starts at 85% for radical-mediated degradation
    # Energy conserved: degradation flux is limited by catalyst sites
    initial_pollutant = 1000.0  # mg/L
    catalyst_sites = 500
    efficiency = 0.85
    
    time_steps = 10
    pollutant_level = initial_pollutant
    
    print("Time | Pollutant Level (mg/L) | Radical Efficiency")
    for t in range(time_steps):
        # Realistic degradation rate (first order kinetics)
        degraded = (pollutant_level * 0.15) * efficiency
        pollutant_level -= degraded
        
        # Energy check: Catalyst poisoning reduces efficiency over time
        efficiency *= 0.98 
        
        print(f"{t} | {pollutant_level:.2f} | {efficiency:.4f}")

if __name__ == "__main__":
    simulate_degradation()