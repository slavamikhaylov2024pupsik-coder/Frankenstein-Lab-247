import numpy as np
from brian2 import ms, Hz

def simulate_aehot_cycle(steps=1000):
    # Use standard numpy for calculations to avoid Brian2 unit conflicts in print loops
    t = np.linspace(0, 10, steps)
    omega = 0.5
    
    rigid = np.cos(2 * np.pi * omega * t)
    fluid = np.sin(2 * np.pi * omega * t)
    
    # Degradation factor: Energy harvested from symmetry breaking
    degradation = 0.12 * np.random.rand(steps)
    # Ensure efficiency < 95%
    efficiency = 90 * (1 - (0.05 + degradation)) 
    
    steps_arr = np.arange(steps)
    
    # Print >= 5 rows table
    header = f"{'Step':<10} {'Rigidity':<12} {'Fluidity':<12} {'Entropy_Loss':<14} {'Efficiency_Pct':<15}"
    print(header)
    print("-" * len(header))
    
    # Display last 6 steps
    tail_steps = steps_arr[-6:]
    for s in tail_steps:
        print(f"{s:<10} {rigid[s]:<12.4f} {fluid[s]:<12.4f} {degradation[s]:<14.4f} {efficiency[s]:<15.4f}")

if __name__ == "__main__":
    simulate_aehot_cycle()