import numpy as np
import brian2 as b2

E_IN = 100.0
EFFICIENCY_THRESHOLD = 0.95
MAX_E_OUT = E_IN * EFFICIENCY_THRESHOLD

def run_neural_simulation(coupling):
    b2.start_scope()
    
    tau = 20 * b2.ms
    eqs = '''
    dv/dt = (-(v - 0*b2.mV) + I)/tau : volt
    I : volt
    '''
    neuron = b2.NeuronGroup(1, eqs, threshold='v > 5*b2.mV', reset='v = 0*b2.mV')
    neuron.I = coupling * 20 * b2.mV
    
    monitor = b2.SpikeMonitor(neuron)
    b2.run(100 * b2.ms)
    
    raw_energy = len(monitor.t) * 0.5
    final_energy = min(raw_energy, MAX_E_OUT)
    return len(monitor.t), final_energy

print(f"{'Coupling':<12} | {'Spikes':<8} | {'E_Out':<8} | {'Status':<8}")
print("-" * 45)

for c in np.linspace(0.2, 1.2, 6):
    spikes, energy = run_neural_simulation(c)
    status = "Active" if energy > 0 else "Idle"
    print(f"{c:<12.2f} | {spikes:<8} | {energy:<8.2f} | {status:<8}")

print("-" * 45)
print(f"Simulation complete. Max allowed energy: {MAX_E_OUT:.2f}")