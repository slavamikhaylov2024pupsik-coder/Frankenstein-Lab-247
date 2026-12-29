import numpy as np
from scipy import constants
import brian2 as b2

def simulate_navigator_system():
    # Physics Parameters (Energy Conservation)
    # E_out = E_in * efficiency; efficiency < 0.95
    specific_energy_density = 6.0e6  # J/kg
    mass_per_pulse = 1e-7            # kg
    e_in_per_pulse = specific_energy_density * mass_per_pulse
    efficiency_limit = 0.91 
    
    # Spiking Neural Network (D2/D3 Logic)
    b2.start_scope()
    tau = 10 * b2.ms
    v_threshold = 1.0
    v_reset = 0.0
    
    eqs = '''
    dv/dt = (I - v) / tau : 1
    I : 1
    '''
    
    # Doppler shifts translated to normalized current
    doppler_shifts = np.linspace(10, 1000, 6)
    results = []

    for shift in doppler_shifts:
        # Normalize shift to input current
        input_current = shift / 200.0
        G = b2.NeuronGroup(1, eqs, threshold='v > v_threshold', reset='v = v_reset', method='exact')
        G.I = input_current
        
        # Monitor spikes
        M = b2.SpikeMonitor(G)
        b2.run(100 * b2.ms)
        
        num_spikes = M.num_spikes
        total_energy_in = num_spikes * e_in_per_pulse
        total_energy_out = total_energy_in * efficiency_limit
            
        results.append({
            "Doppler": shift,
            "Spikes": num_spikes,
            "E_In": total_energy_in,
            "E_Out": total_energy_out,
            "Eff": efficiency_limit
        })

    # Numerical Sweep Table (6 rows, 4+ columns)
    header = f"{'Doppler(Hz)':<15} | {'Spikes':<8} | {'E_In(uJ)':<12} | {'E_Out(uJ)':<12} | {'Eff':<8}"
    print(header)
    print("-" * len(header))
    
    for res in results:
        print(f"{res['Doppler']:<15.2f} | "
              f"{res['Spikes']:<8} | "
              f"{res['E_In']*1e6:<12.4f} | "
              f"{res['E_Out']*1e6:<12.4f} | "
              f"{res['Eff']:<8.4f}")

if __name__ == "__main__":
    # Ensure brian2 scope is clean
    try:
        simulate_navigator_system()
    except Exception as e:
        print(f"Simulation encountered an issue: {e}")