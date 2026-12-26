import numpy as np

# Physical Simulation: Efficiency of PFAS degradation in BTCS reactor
# Efficiency is bounded by thermodynamic constraints (max 95%)

def simulate_degradation(initial_pfas_conc, flow_rate, enzyme_density):
    # Conservation of Energy: efficiency decreases with high throughput
    # degradation_rate = k * enzyme_density * (1 - flow_rate/max_flow)
    
    k = 0.045 # catalytic constant
    max_efficiency = 0.945 # 94.5% limit
    
    # Efficiency calculation
    efficiency = max_efficiency * (1.0 - np.exp(-enzyme_density * k))
    if flow_rate > 100:
        efficiency *= (100 / flow_rate)
        
    degraded_mass = initial_pfas_conc * efficiency
    remaining_mass = initial_pfas_conc - degraded_mass
    
    return efficiency, degraded_mass, remaining_mass

# Parameters
pfas_in = 500.0 # mg/L
flow = 50.0 # L/hr
enzyme = 25.0 # normalized density

eff, degraded, remaining = simulate_degradation(pfas_in, flow, enzyme)

print("Simulation Results for BTCS Reactor:")
print(f"Initial Concentration: {pfas_in} mg/L")
print(f"System Efficiency: {eff*100:.2f} %")
print(f"Degraded Contaminant: {degraded:.2f} mg/L")
print(f"Remaining Contaminant: {remaining:.2f} mg/L")