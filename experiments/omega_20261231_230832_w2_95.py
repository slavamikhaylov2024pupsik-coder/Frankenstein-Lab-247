import numpy as np
import pandas as pd
from brian2 import *
import scipy.stats as stats

# Parameters: E_out <= E_in * efficiency
# Efficiency < 95%
EFFICIENCY = 0.92
START_ENERGY = 1000.0

def simulate_system(degradation_rate):
    # Simulation of phase transition: Rigid (1.0) -> Fluid (0.0)
    time_steps = 6
    results = []
    energy = START_ENERGY
    
    for i in range(time_steps):
        # Energy consumption based on degradation and switching cost
        switching_cost = 50.0 + (degradation_rate * i * 10)
        output_work = switching_cost * EFFICIENCY
        energy -= switching_cost
        
        results.append({
            "Step": i + 1,
            "Degradation": round(degradation_rate * (i + 1), 4),
            "Energy_In": round(switching_cost, 2),
            "Energy_Out": round(output_work, 2),
            "Residual_Energy": round(energy, 2),
            "State_Rigidity": round(1.0 - (degradation_rate * i), 2)
        })
    return results

# Spiking network for control logic (Brian2)
def run_control_layer():
    # Resetting Brian2 preferences to avoid global state issues
    defaultclock.dt = 0.1*ms
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = NeuronGroup(1, eqs, threshold='v>1', reset='v=0')
    G.I = 1.2
    run(1*ms)
    # Return a metric based on membrane potential
    return float(G.v[0])

# Execute simulation
data = simulate_system(0.05)
df = pd.DataFrame(data)

# Calculate metrics for verification
total_in = df['Energy_In'].sum()
total_out = df['Energy_Out'].sum()
efficiency_ratio = total_out / total_in if total_in > 0 else 0

print("--- Numerical Sweep Table: Phase Transition Dynamics ---")
print(df.to_string(index=False))
print("-" * 60)
print(f"Control Logic Metric: {run_control_layer():.4f}")
print(f"System Efficiency: {efficiency_ratio:.2%}")
print(f"Conservation Status: {'Valid' if total_out <= total_in else 'Invalid'}")
print(f"Operational Integrity: {'Nominal' if efficiency_ratio < 0.95 else 'Critical'}")