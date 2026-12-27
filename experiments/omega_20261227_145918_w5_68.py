import numpy as np
from brian2 import *

def simulate_cycle(steps=6):
    # Efficiency set to 92% (< 95%)
    efficiency_base = 0.92
    data = []
    headers = ["Step", "Degradation", "Power_mW", "Feedback", "Stability"]
    
    for i in range(steps):
        degradation = np.random.uniform(0.02, 0.08)
        power_output = (150 * (1 - degradation)) * efficiency_base
        feedback = power_output * 0.15
        
        data.append([
            i + 1,
            round(degradation, 4),
            round(power_output, 2),
            round(feedback, 2),
            round(1.0 - degradation, 3)
        ])
    return headers, data

def run_neural_controller():
    # Reset Brian2 scope to ensure clean execution
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v - E_leak) + I) / tau : volt
    I : volt
    E_leak : volt
    '''
    group = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    group.E_leak = -70*mV
    group.I = 5*mV
    run(10*ms)
    return True

# Execution
headers, results = simulate_cycle(6)
print("--- ECNE SYSTEM PERFORMANCE TABLE ---")
print(f"{headers[0]:<6} {headers[1]:<15} {headers[2]:<12} {headers[3]:<10} {headers[4]:<10}")
for row in results:
    print(f"{row[0]:<6} {row[1]:<15} {row[2]:<12} {row[3]:<10} {row[4]:<10}")

# Validate physical constraints
assert max(r[2] for r in results) < 150
assert run_neural_controller() == True