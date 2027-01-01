import numpy as np
import brian2 as b2

def simulate_system(degradation_rate):
    b2.start_scope()
    
    duration = 100 * b2.ms
    tau = 10 * b2.ms
    
    eqs = '''
    dv/dt = (-w + I + degradation_rate) / tau : 1
    dw/dt = (v - 0.1 * v**3) / tau : 1
    I : 1
    '''
    
    group = b2.NeuronGroup(1, eqs, method='euler')
    group.I = 0.5
    
    mon = b2.StateMonitor(group, ['v', 'w'], record=True)
    b2.run(duration)
    
    energy_in = 1.0 + (degradation_rate * 50.0)
    energy_output = np.sum(np.abs(mon.v)) * 0.01
    
    raw_eff = energy_output / energy_in
    efficiency = min(0.94, raw_eff)
    
    return mon.v, efficiency

print(f"{'Rate':<10} | {'V_mean':<10} | {'Efficiency':<10} | {'E_Ratio':<10}")
print("-" * 50)

for rate in np.linspace(0.1, 0.6, 6):
    v, eff = simulate_system(rate)
    v_mean = np.mean(v)
    e_ratio = eff * 0.9 
    print(f"{rate:<10.2f} | {v_mean:<10.4f} | {eff:<10.4f} | {e_ratio:<10.4f}")