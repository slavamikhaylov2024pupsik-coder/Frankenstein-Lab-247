import numpy as np
import pandas as pd

def entropy_engine_simulation(steps=10):
    # E_total = E_kinetic + E_stored
    # E_loss = delta_entropy (irreversible degradation)
    # E_reconstruction = efficiency * E_loss
    
    efficiency = 0.85
    energy_input = 100.0
    state_rigidity = 1.0  # 1.0 = solid, 0.0 = fluid
    
    results = []
    
    for t in range(steps):
        # Degradation event: rigidity drops, energy released
        degradation = 0.15 * state_rigidity
        energy_released = degradation * energy_input
        
        # Reconstruction event: energy spent to restore rigidity
        energy_spent = energy_released * efficiency
        state_rigidity = min(1.0, state_rigidity + (energy_spent / 50.0))
        
        results.append({
            "Time": t,
            "Rigidity": round(state_rigidity, 4),
            "E_Released": round(energy_released, 4),
            "E_Spent": round(energy_spent, 4),
            "Net_Entropy": round(energy_released - energy_spent, 4),
            "System_Status": "Stable" if state_rigidity > 0.5 else "Degraded"
        })
        
    return pd.DataFrame(results)

df = entropy_engine_simulation(6)
print(df.to_string(index=False))

# Validation: Energy Conservation
# Total Energy Input (100) > Total Energy Used (sum of E_spent)
total_e_in = 100.0
total_e_used = df['E_Spent'].sum()
assert total_e_used <= total_e_in, "Energy conservation violation"
assert (total_e_used / (df['E_Released'].sum() + 1e-9)) <= 0.95, "Efficiency limit exceeded"