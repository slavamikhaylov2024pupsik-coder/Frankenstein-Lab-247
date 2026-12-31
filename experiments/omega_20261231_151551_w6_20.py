import numpy as np
from brian2 import *

# Constants
EFFICIENCY_LIMIT = 0.95
dt = 0.1 * ms

def simulate_degradation_cycle(cycles=6):
    # E_in: energy flux, E_loss: degradation entropy
    e_in = np.linspace(1.0, 6.0, cycles)
    results = []
    
    for i in e_in:
        # Physics: Energy conservation E_out <= E_in
        # System utilizes degradation (i * 0.20) to maintain state
        # Efficiency is kept below 95% (0.80 < 0.95)
        e_loss = i * 0.20 
        e_out = i - e_loss
        efficiency = e_out / i
        
        # State occupancy metric
        occupancy = (e_out * 0.8) / (e_loss + 1e-6)
        
        results.append([
            float(i),
            float(e_loss),
            float(e_out),
            float(efficiency),
            float(occupancy)
        ])
    return results

# Spiking Neural Architecture (Simplified Phase Field Logic)
def run_neural_model():
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v) + I_ext + degradation_source)/tau : 1
    degradation_source : 1
    I_ext : 1
    '''
    G = NeuronGroup(6, eqs, threshold='v>1', reset='v=0', method='euler')
    G.degradation_source = '0.1' 
    G.I_ext = 0.5
    
    # Run simulation sweep
    data = simulate_degradation_cycle(6)
    
    # Print header
    print(f"{'E_In':<10} | {'E_Loss':<10} | {'E_Out':<10} | {'Efficiency':<10} | {'Occupancy':<10}")
    print("-" * 65)
    
    # Print rows
    for row in data:
        print(f"{row[0]:<10.3f} | {row[1]:<10.3f} | {row[2]:<10.3f} | {row[3]:<10.3f} | {row[4]:<10.3f}")

if __name__ == "__main__":
    run_neural_model()