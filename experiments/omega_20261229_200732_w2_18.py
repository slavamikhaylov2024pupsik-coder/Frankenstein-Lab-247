import numpy as np
import brian2
from brian2 import NeuronGroup, SpikeMonitor, run, start_scope, volt, ms, mV

E_IN_JOULES = 1.0
EFFICIENCY_LIMIT = 0.94

def simulate_spiking_core(input_val):
    start_scope()
    tau = 10 * ms
    eqs = '''
    dv/dt = (-v + input_val) / tau : volt
    '''
    G = NeuronGroup(1, eqs, threshold='v > 20*mV', reset='v = 0*mV')
    mon = SpikeMonitor(G)
    run(50 * ms)
    return len(mon.t)

sweep_vals = np.linspace(0.01, 0.06, 6)
print("I_input(V) | Spikes | Energy_Out(J) | Status")
print("-" * 45)

for i in sweep_vals:
    spikes = simulate_spiking_core(i * volt)
    energy_out = float(spikes * 0.05)
    efficiency = energy_out / E_IN_JOULES
    
    status = "OPERATIONAL" if efficiency < EFFICIENCY_LIMIT else "CRITICAL"
    print(f"{i:.3f}      | {spikes:02d}     | {energy_out:.5f}       | {status}")

assert energy_out <= E_IN_JOULES
assert efficiency < 0.95