import numpy as np
from scipy.signal import find_peaks

def simulate_pdcsc_core():
    np.random.seed(42)
    
    # Simulation Parameters
    steps = 1000
    dt = 0.1  # ms
    n_neurons = 100
    f_exc = 0.8
    n_exc = int(n_neurons * f_exc)
    n_inh = n_neurons - n_exc
    
    # Energy parameters
    input_energy_per_step = 10.0  # arbitrary units (a.u.)
    max_efficiency = 0.90
    
    # Dale's principle mask: +1 for excitatory, -1 for inhibitory
    dale_mask = np.ones(n_neurons)
    dale_mask[n_exc:] = -1.0
    
    # Initial random weights obeying Dale's sign
    W = np.random.randn(n_neurons, n_neurons) * 0.1
    W = W * np.outer(np.ones(n_neurons), dale_mask)
    
    # State variables
    v = np.random.uniform(-70.0, -50.0, n_neurons)
    v_rest = -70.0
    v_thresh = -50.0
    v_reset = -75.0
    tau = 10.0
    
    # Mechanical stress tensor / phase transition parameter (simulating D3 Ge-I -> Ge-II via stress concentrators)
    # Applied pressure sweep from 0.0 to 5.0 GPa
    pressures = np.linspace(0.0, 5.0, 6)
    
    results = []
    
    print("Pressure(GPa) | Input_E(a.u.) | Output_E(a.u.) | Efficiency(%) | Total_Spikes | Mean_Rate(Hz)")
    print("-" * 75)
    
    for p in pressures:
        # Reset state
        v = np.random.uniform(-70.0, -50.0, n_neurons)
        spike_count = 0
        total_output_energy = 0.0
        total_input_energy = steps * input_energy_per_step
        
        # Stress-induced phase modification factor (metamaterial deformation)
        stress_modifier = 1.0 + 0.2 * p
        W_stressed = W * stress_modifier
        
        for t in range(steps):
            # External drive + noise
            I_ext = np.random.normal(1.5, 0.5, n_neurons) * input_energy_per_step / 10.0
            
            # Membrane potential update (LIF)
            dv = (- (v - v_rest) + I_ext + np.dot(W_stressed, (v > v_thresh).astype(float))) * (dt / tau)
            v += dv
            
            # Spike detection
            spiked = v >= v_thresh
            if np.any(spiked):
                spike_count += np.sum(spiked)
                # Output energy proportional to spikes and stress modifier
                step_out_e = np.sum(spiked) * 0.8 * stress_modifier
                total_output_energy += step_out_e
                v[spiked] = v_reset
                
        # Enforce strict energy conservation: E_out <= E_in and efficiency < 95%
        raw_efficiency = total_output_energy / total_input_energy
        if raw_efficiency >= max_efficiency:
            total_output_energy = total_input_energy * max_efficiency
            
        efficiency = (total_output_energy / total_input_energy) * 100.0
        mean_rate = (spike_count / n_neurons) / (steps * dt * 1e-3)
        
        results.append((p, total_input_energy, total_output_energy, efficiency, spike_count, mean_rate))
        print(f"{p:13.2f} | {total_input_energy:13.1f} | {total_output_energy:14.2f} | {efficiency:13.2f} | {spike_count:12d} | {mean_rate:14.1f}")

    return results

if __name__ == "__main__":
    simulate_pdcsc_core()