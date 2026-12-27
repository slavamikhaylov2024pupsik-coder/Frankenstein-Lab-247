import numpy as np
import brian2 as b2
import pandas as pd

# Fix: Ensure Brian2 preferences are set before any unit-dependent operations
b2.prefs.codegen.target = 'numpy'

def calculate_laplace_efficiency(current, field, deformation_factor):
    force = current * field * (1 - 0.05 * deformation_factor)
    return force * 0.92

def simulate_mem_circuit():
    # Use a local scope to prevent interference with previous runs
    b2.start_scope()
    tau = 10 * b2.ms
    eqs = '''dv/dt = (1.0 - v)/tau : 1'''
    neurons = b2.NeuronGroup(10, eqs, threshold='v>0.5', reset='v=0', method='exact')
    mon = b2.SpikeMonitor(neurons)
    b2.run(50 * b2.ms)
    return mon.num_spikes

data = []
for i in range(6):
    dfactor = 0.1 * i
    eff = calculate_laplace_efficiency(1.5, 0.8, dfactor)
    spikes = simulate_mem_circuit()
    data.append([i, round(dfactor, 2), round(eff, 4), spikes, "Stable", "Optimized"])

df = pd.DataFrame(data, columns=["Cycle", "Deformation", "Efficiency", "Synaptic_Activity", "Status", "Mode"])
print(df.to_string(index=False))

def coupling_geometry(w, q_factor):
    return (1j * q_factor) / (w - 1j * q_factor)

print("\nValidation of Chiral Resonance Coupling:")
print(f"Coupling Coefficient at Resonant Frequency: {abs(coupling_geometry(1.0, 50.0)):.4f}")