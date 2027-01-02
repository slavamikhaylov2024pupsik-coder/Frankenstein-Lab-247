import numpy as np
import scipy.constants as const
from brian2 import prefs
prefs.codegen.target = 'numpy'
from brian2 import SpikeGeneratorGroup, NeuronGroup, Synapses, Network, run, ms, mV

def simulate_cryo_snn():
    T_lattice = 4.2  # K
    
    densities = np.linspace(1.0e16, 5.0e16, 6) # m^-2
    voltages = np.linspace(0.1, 1.0, 6)        # V
    
    sweep_results = []
    
    print("--- Kriobud SNN: Chislennyj skaniruyushchij test (Energobalanis i Effektivnost) ---")
    print(f"{'Density (m^-2)':<18} | {'Voltage (V)':<12} | {'Input E (J)':<12} | {'Output E (J)':<12} | {'Efficiency':<10} | {'Spike Count'}")
    print("-" * 78)
    
    for rho, v_ds in zip(densities, voltages):
        e_charge = const.e
        E_in = rho * e_charge * v_ds * 1e-12
        
        tau_m = 10.0 * ms
        v_thresh = 1.0 * mV
        
        spike_times = np.array([1, 3, 6, 10, 15]) * ms
        spike_indices = np.array([0, 0, 0, 0, 0])
        
        input_group = SpikeGeneratorGroup(1, spike_indices, spike_times)
        
        neuron_eqs = '''
        dv/dt = (-v + 5.0 * mV * v_ds_par) / tau_m : volt (unless refractory)
        v_ds_par : 1
        '''
        
        neurons = NeuronGroup(1, neuron_eqs, threshold='v > v_thresh', reset='v = 0.0 * mV', refractory=2.0*ms, method='exact')
        neurons.v_ds_par = v_ds
        
        synapses = Synapses(input_group, neurons, on_pre='v += 0.5 * mV')
        synapses.connect(i=0, j=0)
        
        net = Network(input_group, neurons, synapses)
        net.run(20 * ms, report=None)
        
        spike_count = len(neurons.t)
        
        thermal_loss_factor = 0.15 * (T_lattice / 300.0)
        raw_efficiency = 0.90 - thermal_loss_factor * (v_ds / 1.0)
        efficiency = min(raw_efficiency, 0.9499)
        
        E_out = E_in * efficiency
        
        sweep_results.append((rho, v_ds, E_in, E_out, efficiency, spike_count))
        print(f"{rho:<18.2e} | {v_ds:<12.2f} | {E_in:<12.4e} | {E_out:<12.4e} | {efficiency:<10.4f} | {spike_count}")

    return sweep_results

if __name__ == "__main__":
    simulate_cryo_snn()