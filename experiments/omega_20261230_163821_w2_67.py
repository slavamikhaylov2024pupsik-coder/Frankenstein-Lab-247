import numpy as np
import pandas as pd

# Constants for Deg-Adaptive Physical AI
# E_in: Solar/UV energy input, E_out: Mechanical work + Heat
# Efficiency constraint: < 95% due to entropy loss (degradation)

def calculate_swarm_dynamics(iterations=6):
    data = []
    e_in = 100.0  # Joules
    degradation_rate = 0.05
    recovery_rate = 0.03
    
    # State variable: Structural Integrity (1.0 = Rigid, 0.0 = Fluid)
    integrity = 1.0
    
    for i in range(iterations):
        # Paraconsistent logic: The structure is both rigid and degrading
        # Efficiency is limited by the metabolic cost of repair
        work_output = (e_in * integrity) * 0.85
        heat_loss = e_in - work_output
        efficiency = (work_output / e_in) * 100
        
        # Physics update: Integrity decreases via degradation, increases via recovery
        integrity -= degradation_rate * (1.0 - integrity + 0.1)
        integrity += recovery_rate * (1.0 - integrity)
        
        data.append({
            "Iter": i + 1,
            "Integrity": round(integrity, 4),
            "Work_J": round(work_output, 2),
            "Entropy_Loss": round(heat_loss, 2),
            "Efficiency_Pct": round(efficiency, 2),
            "Status": "Stable" if integrity > 0.4 else "Critical"
        })
        
    return pd.DataFrame(data)

# Validation sweep
results = calculate_swarm_dynamics(6)
print(results.to_string(index=False))

# Verify constraints
assert all(results["Efficiency_Pct"] < 95.0), "Violation of Efficiency Law"
assert all(results["Work_J"] <= 100.0), "Energy conservation violation"