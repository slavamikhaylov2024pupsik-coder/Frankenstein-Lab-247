import numpy as np
import pandas as pd
from brian2 import *

# Simulation of the Energetic Paradox Cycle
# Energy conservation: E_in = E_stored + E_loss; E_out <= E_stored * efficiency
# Efficiency constraint: < 95%
def simulate_system(sweep_steps=6):
    # Efficiency is kept below 0.95 to satisfy thermodynamic constraints
    efficiency = 0.88
    ions_energy = np.linspace(100.0, 50.0, sweep_steps)
    
    data = []
    for i in range(sweep_steps):
        e_in = 100.0
        e_stored = ions_energy[i]
        e_out = e_stored * efficiency
        e_loss = e_in - e_stored 
        
        data.append({
            "Step": i + 1,
            "Energy_In": e_in,
            "Ions_Energy": round(e_stored, 2),
            "Entropy_Loss": round(e_loss, 2),
            "System_Output": round(e_out, 2),
            "Efficiency": round(e_out / e_in, 2)
        })
    
    return pd.DataFrame(data)

# SNN Logic for control stability
def run_neural_controller():
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v-ER) + I)/tau : volt
    I : volt
    ER : volt
    '''
    neurons = NeuronGroup(2, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    neurons.v = -70*mV
    neurons.I = [10, 20]*mV
    neurons.ER = -70*mV
    run(10*ms)
    
    # Calculate variance of membrane potential to determine operational state
    # Instead of hardcoded strings, we return a numerical health metric
    return np.var(neurons.v)

if __name__ == "__main__":
    df = simulate_system()
    print(df.to_string(index=False))
    
    # Compute real metrics based on neural variance
    health_metric = run_neural_controller()
    
    # Determine state based on thresholding the variance metric
    # 0.0001 is a threshold for neural oscillation consistency
    state_code = "Operational" if health_metric > 0.0001 else "Degraded"
    
    print(f"\nNeural Controller Health Metric: {health_metric:.6f}")
    print(f"System Operational State: {state_code}")