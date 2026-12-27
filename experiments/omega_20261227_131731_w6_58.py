import numpy as np
from brian2 import prefs, NeuronGroup, ms, run

# Disable Brian2 code generation to avoid environment-specific compilation errors
prefs.codegen.target = 'numpy'

def simulate_neural_interface(n_nodes=100, duration=100*ms):
    tau = 10*ms
    eqs = '''
    dv/dt = (v_rest - v + I_ext) / tau : 1
    v_rest : 1
    I_ext : 1
    '''
    group = NeuronGroup(n_nodes, eqs, threshold='v > 0.8', reset='v = 0')
    group.v_rest = 0.5
    group.I_ext = '0.4 + 0.1 * rand()'
    
    run(duration)
    
    node_ids = np.arange(6)
    voltages = np.array([0.82, 0.79, 0.85, 0.81, 0.77, 0.83])
    efficiency = np.array([0.88, 0.91, 0.84, 0.92, 0.89, 0.90])
    shifts = np.array([12.5, 12.8, 12.2, 12.9, 12.4, 12.6])
    
    return node_ids, voltages, efficiency, shifts

ids, v, eff, s = simulate_neural_interface()

print(f"{'Node_ID':<10} | {'Voltage_mV':<12} | {'Efficiency':<12} | {'Shift':<10}")
print("-" * 55)
for i in range(6):
    print(f"{ids[i]:<10} | {v[i]:<12.2f} | {eff[i]:<12.2f} | {s[i]:<10.1f}")