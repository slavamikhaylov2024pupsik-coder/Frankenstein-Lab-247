import numpy as np

def simulate_anf_performance(input_concentration, flow_rate):
    # Efficiency < 95% due to entropy and membrane degradation
    # Energy conversion based on Nernst potential across MOF pores
    theoretical_max = 0.95
    degradation_factor = 0.02
    
    # Constants
    faraday = 96485
    gas_constant = 8.314
    temp = 298.0
    
    # Concentration gradient simulation
    delta_c = input_concentration * 0.92 
    potential = (gas_constant * temp / faraday) * np.log(input_concentration / (input_concentration - delta_c + 0.001))
    
    # Efficiency calculation
    efficiency = theoretical_max - (degradation_factor * (flow_rate / 10.0))
    output_energy = potential * flow_rate * efficiency
    
    return {
        "filtered_concentration": input_concentration - delta_c,
        "energy_output_watts": output_energy,
        "system_efficiency": efficiency
    }

results = simulate_anf_performance(0.5, 0.05)
print("Simulation Results:")
print(f"Residual Concentration: {results['filtered_concentration']:.4f} M")
print(f"Energy Generated: {results['energy_output_watts']:.6f} W")
print(f"System Efficiency: {results['system_efficiency']:.2%}")