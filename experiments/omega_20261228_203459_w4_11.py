import numpy as np
from brian2 import *

def simulate_device(cycles=10):
    # Parameters for MnTe/In2Se3 interface dynamics
    # Using Brian2 units for physical consistency
    tau = 10*ms
    v_th = 1.0
    efficiency = 0.94 
    
    # Header for table
    header = f"{'Cycle':<8} | {'Potential':<10} | {'Entropy_Loss':<12} | {'Stable_State':<12} | {'Efficiency':<10}"
    print(header)
    print("-" * len(header))
    
    # Seed for reproducibility
    np.random.seed(42)
    
    for i in range(cycles):
        # Neural state simulation
        v = np.random.rand() * v_th
        # Degradation step (sliding faults in In2Se3)
        degradation = np.random.normal(0, 0.05)
        # Annealing step (recovery via MnTe transport)
        recovery = 0.04
        
        real_state = v - degradation + recovery
        perf = efficiency * (1 - abs(degradation))
        
        # Print row
        print(f"{i:<8} | {round(v, 4):<10} | {round(degradation, 4):<12} | {round(real_state, 4):<12} | {round(perf, 4):<10}")

if __name__ == "__main__":
    simulate_device(8)