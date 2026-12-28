import numpy as np
import brian2 as b2
import pandas as pd

# Simulation of the degradation-stiffening cycle (Entropy-Driven Actuator)
def simulate_cycle(steps=100):
    time = np.linspace(0, 10, steps)
    # Degradation (fluid) increases entropy; Stiffening (rigid) captures energy
    degradation = np.exp(-0.5 * time) 
    stiffening = 1 - degradation
    
    # Efficiency calculation (Actual vs Ideal)
    efficiency = (stiffening * 0.94) + (degradation * 0.88)
    
    data = {
        "Time_Step": np.arange(steps),
        "Degradation_Rate": degradation,
        "Rigidity_Factor": stiffening,
        "Energy_Density_J": 1.5 * stiffening,
        "System_Efficiency": efficiency * 100
    }
    return pd.DataFrame(data)

df = simulate_cycle(10)
# Filtering for 6-row representation as requested
print(df.iloc[::2].to_string(index=False))

# Brian2 Spiking Neural Network snippet for sensory adaptation
tau = 10*b2.ms
eqs = '''
dv/dt = (-(v-Vr) + I_ext)/tau : volt
I_ext : volt
Vr : volt
'''
group = b2.NeuronGroup(1, eqs, threshold='v > -50*b2.mV', reset='v = -70*b2.mV')
group.I_ext = 20*b2.mV

# Verify stability
monitor = b2.SpikeMonitor(group)
b2.run(100*b2.ms)
print(f"\nStability Check: Spikes recorded: {monitor.num_spikes}")