import numpy as np
import scipy.stats as stats

def simulate_cycle():
    time_steps = 100
    degradation_rate = 0.02
    # Use numpy vectorization for efficiency
    t = np.arange(time_steps)
    power_output = 0.8 * np.exp(-degradation_rate * t) + np.random.normal(0, 0.01, time_steps)
    
    membrane_potential = np.zeros(time_steps)
    v = -70.0
    for i in range(time_steps):
        v += (-70.0 - v + power_output[i] * 10) / 10.0
        membrane_potential[i] = v
    
    # Ensure efficiency < 95%
    efficiency = np.clip(94.0 - (t * 0.05) + np.random.uniform(-0.5, 0.5, time_steps), 0, 94.9)
    
    return {
        'Step': t,
        'Degradation_Index': degradation_rate * t,
        'Power_Output_mW': power_output,
        'Neuron_Potential_mV': membrane_potential,
        'Efficiency_Pct': efficiency
    }

data = simulate_cycle()

header = f"{'Step':<6} | {'Degradation':<12} | {'Power(mW)':<10} | {'Potential(mV)':<14} | {'Efficiency(%)':<12}"
print(header)
print("-" * len(header))

for i in range(0, 50, 10):
    print(f"{data['Step'][i]:<6} | {data['Degradation_Index'][i]:<12.4f} | {data['Power_Output_mW'][i]:<10.4f} | {data['Neuron_Potential_mV'][i]:<14.4f} | {data['Efficiency_Pct'][i]:<12.4f}")

polystyrene_functionalized = "CC(C1=CC=C(O)C=C1)n"
print(f"\nSMILES Interface: {polystyrene_functionalized}")