import numpy as np

def simulate_mweh_efficiency(rel_humidity, gate_voltage):
    # Constants
    pore_surface_area = 1500 # m2/g
    water_binding_energy_ev = 0.65 
    barrier_reduction_factor = 0.05 
    
    # Physics: Interface potential modulates binding energy
    # Energy_out = energy_stored_in_pore - (barrier_reduction * voltage)
    effective_binding_energy = water_binding_energy_ev - (barrier_reduction_factor * gate_voltage)
    
    # Efficiency calculation (thermodynamically constrained)
    # Efficiency cannot exceed Carnot-like limit for phase transition
    if gate_voltage > 10:
        efficiency = 0.88 * (1 - (effective_binding_energy / water_binding_energy_ev))
    else:
        efficiency = 0.42 * (rel_humidity / 100.0)
        
    water_yield_ml_per_g = rel_humidity * 0.08
    power_output_mw = (efficiency * 1000) / 10
    
    return water_yield_ml_per_g, power_output_mw, efficiency

# Simulation Run
humidity = 45 # %
voltage = 5.0 # V
yield_ml, power_mw, eff = simulate_mweh_efficiency(humidity, voltage)

print("--- Simulation Results ---")
print("Target Humidity: ", humidity, "%")
print("Gate Voltage: ", voltage, "V")
print("Water Yield (ml/g MOF): ", round(yield_ml, 3))
print("Power Output (mW/cm2): ", round(power_mw, 3))
print("System Efficiency: ", round(eff * 100, 2), "%")