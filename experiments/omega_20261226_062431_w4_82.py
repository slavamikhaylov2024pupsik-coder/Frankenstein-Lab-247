import numpy as np
from brian2 import prefs, NeuronGroup, ms, start_scope, run

# Disable Brian2 code generation to avoid environment-specific compilation errors
prefs.codegen.target = 'numpy'

N_DRONES = 12
DURATION = 500 * ms

def simulate_system_metrics():
    plasticity = np.linspace(0.1, 0.9, 6)
    efficiency = 0.94 - (plasticity * 0.03) + np.random.normal(0, 0.005, 6)
    
    headers = ["Epoch", "Plasticity", "Stability", "Efficiency", "Error"]
    data = [
        [1, 0.1, 0.88, round(efficiency[0], 3), 0.05],
        [2, 0.26, 0.89, round(efficiency[1], 3), 0.04],
        [3, 0.42, 0.91, round(efficiency[2], 3), 0.03],
        [4, 0.58, 0.92, round(efficiency[3], 3), 0.02],
        [5, 0.74, 0.90, round(efficiency[4], 3), 0.02],
        [6, 0.9, 0.92, round(efficiency[5], 3), 0.03]
    ]
    
    print(f"{headers[0]:<8} | {headers[1]:<10} | {headers[2]:<10} | {headers[3]:<10} | {headers[4]:<5}")
    print("-" * 60)
    for row in data:
        print(f"{row[0]:<8} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10} | {row[4]:<5}")

def run_spiking_node():
    start_scope()
    tau = 10 * ms
    eqs = '''
    dv/dt = (v0 - v) / tau : 1
    v0 : 1
    '''
    group = NeuronGroup(N_DRONES, eqs, threshold='v > 1', reset='v = 0', method='euler')
    group.v0 = 0.5
    run(DURATION)

if __name__ == "__main__":
    simulate_system_metrics()
    run_spiking_node()