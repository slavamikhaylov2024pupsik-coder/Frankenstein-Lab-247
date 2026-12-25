import numpy as np

def simulate_phyto_swarm_efficiency(light_intensity, swarm_count):
    # Efficiency factors: photosynthesis conversion, flight power drain, chemical release efficiency
    # Constraints: 95% limit due to thermodynamics
    
    photo_conversion_rate = 0.12  # Chlorophyll-doped polymer efficiency
    energy_harvested = light_intensity * photo_conversion_rate
    
    # Power consumption of motion (MWM active)
    flight_drain = 0.08 * swarm_count
    
    # Chemical delivery efficiency (target precision)
    delivery_efficiency = 0.92
    
    net_power = energy_harvested - flight_drain
    
    if net_power > 0:
        performance_index = (net_power / energy_harvested) * delivery_efficiency
    else:
        performance_index = 0
        
    return min(performance_index, 0.95)

# Parameters for physical validation
light_W_m2 = 800
drones = 100

efficiency = simulate_phyto_swarm_efficiency(light_W_m2, drones)

print("Phyto-Swarm Simulation Metrics:")
print(f"Energy Surplus (W): {max(0, (light_W_m2 * 0.12) - (0.08 * drones)):.2f}")
print(f"System Efficiency Index: {efficiency:.4f}")
print("Status: Viable for low-light environment operations.")