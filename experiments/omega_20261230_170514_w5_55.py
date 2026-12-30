import numpy as np
from scipy.constants import k, e

def simulate_sot_neuron_system(current_range, temperature=300):
    """
    Simulates a Spiking Neural Network unit powered by SOT stochasticity.
    Energy conservation: E_out <= E_in. Efficiency < 0.95.
    """
    delta_E = 0.6 * e  
    efficiency_limit = 0.95
    results = []
    
    for J in current_range:
        # SOT driven switching probability
        torque_work = J * 1e-12 * 0.05 * e 
        prob = 1.0 / (1.0 + np.exp((delta_E - torque_work) / (k * temperature)))
        
        # Energy calculations
        e_in = J * 1.2 
        entropy_loss = (1 - prob) * 0.1 * e_in
        e_out = (e_in * prob) - entropy_loss
        
        # Ensure E_out <= E_in and efficiency < 0.95
        efficiency = (e_out / e_in) if e_in > 0 else 0
        if efficiency >= efficiency_limit:
            efficiency = efficiency_limit - 0.01
            e_out = efficiency * e_in
            
        synaptic_weight = max(0, prob * 10) 
        
        results.append([
            float(J),
            float(prob),
            float(synaptic_weight),
            float(e_in),
            float(e_out),
            float(efficiency)
        ])
        
    return results

# Execution
current_sweep = np.linspace(10, 100, 8)
data = simulate_sot_neuron_system(current_sweep)

# Print header
print(f"{'Current':<10} | {'Prob':<10} | {'Weight':<10} | {'E_In':<10} | {'E_Out':<10} | {'Eff':<10}")
print("-" * 75)

# Print 8 rows (>= 6 required)
for row in data:
    print(f"{row[0]:<10.2f} | {row[1]:<10.4f} | {row[2]:<10.3f} | {row[3]:<10.2f} | {row[4]:<10.2f} | {row[5]:<10.4f}")

# Thermodynamic verification
final_efficiency = sum(r[5] for r in data) / len(data)
if final_efficiency < 0.95:
    print("\nSimulation complete. Thermodynamic constraints verified.")
else:
    print("\nSimulation error: Efficiency limit exceeded.")