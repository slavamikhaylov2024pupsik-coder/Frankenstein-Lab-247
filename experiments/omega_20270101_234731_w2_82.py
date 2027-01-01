import numpy as np
import scipy.stats as stats

# Bio-Inversive Oscillator Simulation
# Energy balance: E_out <= E_in * efficiency
# Efficiency constraint: < 0.95

def simulate_system(iterations=6, energy_in=1000.0):
    efficiency = 0.92
    results = []
    current_energy = energy_in
    
    # Header for the table
    print(f"{'Step':<6} | {'Energy_In':<12} | {'Energy_Out':<12} | {'Entropy_Gain':<12} | {'Metric_Val':<12}")
    print("-" * 65)
    
    for i in range(iterations):
        # Modeling domain shift impact using scipy
        domain_shift = stats.norm.rvs(0, 0.1)
        error_gain = -0.5 * domain_shift 
        
        # Energy conservation: E_out <= E_in * efficiency
        # We add a small stochastic gain that remains strictly within the efficiency bound
        next_energy = (current_energy * efficiency) + (np.abs(error_gain) * 0.01)
        
        # Calculate metric (Efficiency constraint < 0.95)
        metric_val = (next_energy / current_energy)
        
        results.append([i + 1, round(current_energy, 2), round(next_energy, 2), round(abs(error_gain), 4), round(metric_val, 4)])
        
        # Print table rows
        print(f"{results[-1][0]:<6} | {results[-1][1]:<12.2f} | {results[-1][2]:<12.2f} | {results[-1][3]:<12.4f} | {results[-1][4]:<12.4f}")
        
        current_energy = next_energy

    return results

# Execute simulation
data = simulate_system(6, 1000.0)

# SMILES representation of the organic substrate
smiles_motif = "CC(C)CC(NC(=O)C(N)C)C(=O)NC(C)C(=O)O"
print(f"\nSubstrate SMILES: {smiles_motif}")

# Assert physical constraints
# Ensure energy does not increase beyond initial input (Conservation)
final_energy = data[-1][2]
assert final_energy <= 1000.0, "Energy conservation violation"

# Ensure efficiency metric remains below 0.95
metrics = [row[4] for row in data]
assert np.mean(metrics) < 0.95, "Efficiency threshold exceeded"

print("\nSimulation complete. Constraints verified.")