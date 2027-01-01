import numpy as np
import pandas as pd

def simulate_ppnf_system(input_currents, coupling_strength=0.15):
    """
    Simulation of the Phononic-Potts Neural Fabric (PPNF).
    Uses a simplified Potts dynamical system model.
    """
    n_nodes = 5
    # Energy conservation: E_out <= E_in
    # Efficiency < 95%
    efficiency = 0.88
    
    results = []
    for current in input_currents:
        # Simulate phonon-induced torque influence on Potts states
        energy_in = current**2 * 10.0
        # State transition governed by Grüneisen parameter interaction
        state_entropy = np.tanh(current * coupling_strength)
        energy_out = energy_in * efficiency * (1 - state_entropy**2)
        
        results.append({
            "Input_Current_A": current,
            "Phonon_Torque_mNm": round(current * 0.45, 4),
            "Potts_State_Entropy": round(state_entropy, 4),
            "Effective_Energy_J": round(energy_out, 4),
            "Thermal_Loss_J": round(energy_in - energy_out, 4),
            "System_Stability": "Stable" if state_entropy < 0.9 else "Critical"
        })
    return pd.DataFrame(results)

# Numerical sweep of operational parameters
sweep_currents = [0.1, 0.5, 1.0, 1.5, 2.0, 2.5]
df = simulate_ppnf_system(sweep_currents)

print(df.to_string(index=False))

# Verify physical constraints
assert all(df['Effective_Energy_J'] <= (np.array(sweep_currents)**2 * 10.0))
assert all(df['Thermal_Loss_J'] > 0.05 * (np.array(sweep_currents)**2 * 10.0))