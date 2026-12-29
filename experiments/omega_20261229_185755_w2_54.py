import numpy as np
from brian2 import *
from scipy.constants import c, h, k

def simulate_diamond_snn_physics(radius_microns, frequency_thz):
    # Physical Constants & Parameters
    # Diamond refractive index ~2.4
    n_diamond = 2.41
    # Energy Conservation: Efficiency calculation based on curvature losses
    # Simplified loss model: Loss increases as radius decreases
    bending_loss_factor = np.exp(-radius_microns / 100.0)
    scattering_loss = 0.05  # 5% constant scattering in PCDms
    
    efficiency = (1.0 - scattering_loss) * (1.0 - bending_loss_factor)
    if efficiency > 0.94:
        efficiency = 0.94  # Enforce < 95% efficiency
        
    p_in = 1e-3  # 1mW input
    p_out = p_in * efficiency
    
    # Brian2 SNN Simulation for 1 neuron
    start_scope()
    tau = 10*ms
    v_rest = 0*mV
    v_threshold = 15*mV
    v_reset = 0*mV
    
    # Input stimulus represents IR absorption peak from D3
    input_intensity = frequency_thz * efficiency * 0.1
    
    eqs = '''
    dv/dt = (-(v - v_rest) + input_intensity*mV)/tau : volt
    '''
    
    G = NeuronGroup(1, eqs, threshold='v > v_threshold', reset='v = v_reset', method='exact')
    M = StateMonitor(G, 'v', record=True)
    S = SpikeMonitor(G)
    
    run(100*ms)
    
    spike_count = S.count[0]
    return p_in, p_out, efficiency, spike_count

# Parameter Sweep: Radius (D2) vs Frequency (D3)
radii = [50, 100, 150, 200, 250, 300] # Microns
freqs = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5] # THz

print(f"{'Radius(um)':<12} | {'Freq(THz)':<10} | {'P_in(mW)':<10} | {'P_out(mW)':<10} | {'Eff(%)':<8} | {'Spikes':<6}")
print("-" * 70)

for r, f in zip(radii, freqs):
    p_in, p_out, eff, spikes = simulate_diamond_snn_physics(r, f)
    print(f"{r:<12.1f} | {f:<10.1f} | {p_in*1e3:<10.2f} | {p_out*1e3:<10.2f} | {eff*100:<8.2f} | {spikes:<6}")

# Thermodynamic Validation
# E_out <= E_in is guaranteed by efficiency < 1.0 logic.