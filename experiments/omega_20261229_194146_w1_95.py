import numpy as np
import pandas as pd

def simulate_degradation_cycle(n_steps=6):
    """
    Simulates the energy-balanced degradation-regeneration cycle.
    E_out = E_in * (1 - entropy_loss)
    Efficiency constraint: < 0.95
    """
    data = []
    e_in = 1.0
    for i in range(n_steps):
        # Stochastic degradation factor proportional to thermal noise
        degradation = np.random.uniform(0.05, 0.15)
        # Energy output restricted by efficiency constraint
        eff = 0.94 - degradation
        e_out = e_in * eff
        
        # Stability index: recovery is proportional to current intensity
        stability = (e_in - e_out) * 10
        
        data.append([i, e_in, e_out, eff, degradation, stability])
        e_in = e_out + (degradation * 0.5) # Feedback loop
        
    return pd.DataFrame(data, columns=['Step', 'E_in', 'E_out', 'Efficiency', 'Degradation', 'Stability'])

# Generate validation sweep
df = simulate_degradation_cycle(6)
print(df.to_string(index=False))

# Formula validation: SOT Switching Probability (Taniguchi et al. approximation)
def switching_probability(thermal_noise, torque):
    # P = 1 - exp(-t/tau)
    tau_0 = 1e-9
    return 1 - np.exp(-(torque / (thermal_noise + 1e-12)) * tau_0)

print("\nValidation SOT Probability Sweep:")
for t in np.linspace(0.1, 0.6, 6):
    print(f"Torque: {t:.2f} | Prob: {switching_probability(0.05, t):.4f}")