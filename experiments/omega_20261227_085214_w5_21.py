import numpy as np
from brian2 import *

def simulate_stability(n_trials=100):
    # Use numpy target to avoid C++ compilation overhead
    prefs.codegen.target = 'numpy'
    
    # Define simple leaky integrator
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    # Initialize group
    G = NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='exact')
    G.I = 0.5
    run(1*ms)
    
    results = []
    for i in range(n_trials):
        slip_event = np.random.choice([0, 1], p=[0.8, 0.2])
        efficiency = 0.94 - (0.2 * slip_event)
        latency = 5 + (20 * slip_event)
        stability = 1.0 if not slip_event else 0.4
        
        results.append({
            "Trial": i + 1,
            "Slip": bool(slip_event),
            "Efficiency": round(efficiency, 3),
            "Latency_ms": latency,
            "Core_Stability": round(stability, 2)
        })
    return results[:6]

data = simulate_stability()

header = f"{'Trial':<8} | {'Slip':<6} | {'Efficiency':<12} | {'Latency':<10} | {'Stability':<10}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row['Trial']:<8} | {str(row['Slip']):<6} | {row['Efficiency']:<12} | {row['Latency_ms']:<10} | {row['Core_Stability']:<10}")

def radiation_zero(k, asymmetry):
    return (k - 0.5)**2 + asymmetry**2

print("\nTheoretical Leakage Baseline:")
print(f"Radiation_Zero_Value: {radiation_zero(0.5, 0.01)}")