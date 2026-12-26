import numpy as np

def simulate_energy_harvesting(area_sqm, intensity_w_sqm, efficiency, degradation_rate):
    # Physics Simulation: Organic Phyto-Photovoltaic Output
    # efficiency < 0.95 (Thermodynamic limit for organic biological complex)
    
    time_hours = np.linspace(0, 10, 100)
    # Energy decay function based on biological degradation
    output_power = (area_sqm * intensity_w_sqm * efficiency) * np.exp(-degradation_rate * time_hours)
    
    # Use scipy.integrate.trapezoid as np.trapz is deprecated in newer NumPy versions
    from scipy.integrate import trapezoid
    total_energy_wh = trapezoid(y=output_power, x=time_hours) / 1000
    
    print(f"Simulation Parameters:")
    print(f"Area: {area_sqm} m^2")
    print(f"Input Intensity: {intensity_w_sqm} W/m^2")
    print(f"Initial Efficiency: {efficiency * 100} %")
    print(f"Degradation Constant: {degradation_rate}")
    print(f"Total Harvested Energy (10 hours): {total_energy_wh:.4f} kWh")
    
    return output_power

# Constants
area = 2.0 
intensity = 800 
eff = 0.22 
decay = 0.05 

output = simulate_energy_harvesting(area, intensity, eff, decay)