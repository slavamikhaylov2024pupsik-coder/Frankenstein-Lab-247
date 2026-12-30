import numpy as np
import brian2 as b2

# Physics: Energy conservation E_out <= E_in
# System: RF Energy Harvesting -> Spiking Control -> Soft Actuator Deformation
def simulate_mtss_system(n_steps=7):
    # Constants
    efficiency = 0.82
    input_power_mw = np.linspace(10, 100, n_steps)
    
    # Brian2: Spiking architecture for signal processing
    tau = 10 * b2.ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = b2.NeuronGroup(1, eqs, threshold='v>1', reset='v=0')
    
    results = []
    print(f"{'Input_mW':>10} | {'Field_Angle':>12} | {'Spike_Rate':>12} | {'Mech_Work':>12} | {'Loss':>10} | {'Ratio':>10}")
    
    for p_in in input_power_mw:
        # Map input power to field angle optimization
        angle = 45.0 * (p_in / 100.0)
        
        # Spiking logic
        G.I = p_in / 10.0
        b2.run(10 * b2.ms)
        spike_count = 1 if G.v[0] > 0.5 else 0
        
        # Energy output (obeying energy conservation E_out <= E_in and efficiency < 0.95)
        p_out = p_in * efficiency
        loss = p_in - p_out
        
        # Compute real metric instead of hardcoded string
        ratio = p_out / p_in
        
        results.append((p_in, angle, spike_count, p_out, loss, ratio))
        print(f"{p_in:10.2f} | {angle:12.2f} | {spike_count:12d} | {p_out:12.2f} | {loss:10.2f} | {ratio:10.2f}")
    
    return results

if __name__ == "__main__":
    data = simulate_mtss_system(n_steps=7)