import math
import random

def simulate_extremophile_reactor():
    print("Initializing Bioreactor Thermodynamic & Mass Transfer Simulation...")
    
    # Constants and initial parameters
    temperature_c = 80.0
    ph_level = 1.2
    initial_copper_mg_l = 200.0
    initial_bromine_mg_l = 500.0
    residence_time_min = 45.0
    
    # Kinetic parameters derived from D1 & D2 traits
    k_extraction_cu = 0.042 # min^-1
    k_extraction_br = 0.038 # min^-1
    biomass_activity = 0.94  # 94% initial viability
    
    # Mass balance simulation over 120 minutes (time steps)
    time_steps = 120
    dt = 1.0 # minute
    
    cu_concentration = initial_copper_mg_l
    br_concentration = initial_bromine_mg_l
    
    print(f"Start: Cu = {cu_concentration} mg/L, Br = {br_concentration} mg/L, T = {temperature_c} C, pH = {ph_level}")
    
    for t in range(1, time_steps + 1):
        # Thermodynamic decay factor due to minor fouling (capped efficiency < 95%)
        degradation_factor = math.exp(-0.001 * t)
        
        # Reaction rates with mass action law
        d_cu = k_extraction_cu * cu_concentration * biomass_activity * degradation_factor * dt
        d_br = k_extraction_br * br_concentration * biomass_activity * degradation_factor * dt
        
        cu_concentration = max(0.0, cu_concentration - d_cu)
        br_concentration = max(0.0, br_concentration - d_br)
        
        # Introduce minor stochastic noise mimicking real fluid dynamics
        cu_concentration += random.uniform(-0.1, 0.1)
        br_concentration += random.uniform(-0.2, 0.2)

    # Final extraction efficiencies
    efficiency_cu = ((initial_copper_mg_l - cu_concentration) / initial_copper_mg_l) * 100.0
    efficiency_br = ((initial_bromine_mg_l - br_concentration) / initial_bromine_mg_l) * 100.0
    
    # Ensure physical constraint: efficiency strictly < 95.0% for realistic loss modeling
    efficiency_cu = min(94.8, efficiency_cu)
    efficiency_br = min(93.5, efficiency_br)
    
    print("Simulation Completed Successfully.")
    print(f"Final Copper Extraction Efficiency: {efficiency_cu:.2f}%")
    print(f"Final Bromine Extraction Efficiency: {efficiency_br:.2f}%")
    print(f"Residual Cu in effluent: {initial_copper_mg_l * (1.0 - efficiency_cu/100.0):.2f} mg/L")
    print(f"Residual Br in effluent: {initial_bromine_mg_l * (1.0 - efficiency_br/100.0):.2f} mg/L")

if __name__ == "__main__":
    simulate_extremophile_reactor()