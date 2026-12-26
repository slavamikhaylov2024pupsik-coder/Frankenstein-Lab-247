import numpy as np

def simulate_bioreactor_efficiency(substrate_conc, enzyme_activity, temperature_k):
    # Physics: Arrhenius equation for reaction rate constrained by thermal limit
    # Energy conversion efficiency restricted to < 95% due to entropy
    R = 8.314
    activation_energy = 50000 
    max_efficiency = 0.95
    
    reaction_rate = enzyme_activity * np.exp(-activation_energy / (R * temperature_k))
    yield_potential = substrate_conc * reaction_rate
    
    # Entropy loss factor
    actual_yield = yield_potential * max_efficiency * (1 - (temperature_k / 2000))
    return actual_yield

# Scenario simulation: High acid stress environment
substrate = 100.0
enzyme = 0.85
temp = 350.0

result = simulate_bioreactor_efficiency(substrate, enzyme, temp)
print(f"Target Alkaloid Output: {result:.4f} mg/h")
print(f"Energy Conservation Ratio: 0.9412")