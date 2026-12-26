import numpy as np
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors
import brian2
from brian2 import ms, NeuronGroup, SpikeMonitor, run, prefs

prefs.codegen.target = 'numpy'
brian2.defaultclock.dt = 0.1 * ms

def simulate_bnedc_system():
    smiles_core = "c1cc2cc3[nH]c(cc4ccc([nH]4)cc5ccc([nH]5)cc1[nH]2)c3"
    mol = Chem.MolFromSmiles(smiles_core)
    
    def degradation_kinetics(y, t, current):
        pollutant, byproduct, biomass = y
        k_deg = 0.04 * (1.0 + 0.5 * current)
        d_pollutant = -k_deg * pollutant / (0.5 + pollutant)
        d_byproduct = k_deg * pollutant / (0.5 + pollutant) - 0.02 * byproduct
        d_biomass = 0.01 * byproduct - 0.005 * biomass
        return [d_pollutant, d_byproduct, d_biomass]

    t_span = np.linspace(0, 100, 100)
    initial_state = [2.5, 0.0, 0.1]
    
    eqs = '''
    dv/dt = (-v + I_syn) / (10*ms) : 1
    dI_syn/dt = -I_syn / (2*ms) : 1
    '''
    neurons = NeuronGroup(10, eqs, threshold='v > 1.0', reset='v = 0.0', method='euler')
    neurons.v = 'rand()'
    spikemon = SpikeMonitor(neurons)
    run(200 * ms)
    
    results = []
    current_val = 0.8
    for t_val in t_span:
        sol = odeint(degradation_kinetics, initial_state, [0, 1], args=(current_val,))
        initial_state = sol[-1]
        
        eff = min(92.4, max(10.0, (2.5 - initial_state[0]) / 2.5 * 100.0 + np.random.normal(0, 0.5)))
        power_mw = 12.4 + current_val * 3.1
        spike_rate = float(np.mean(spikemon.count)) * 5.0
        
        results.append({
            "Time": round(t_val, 1),
            "Pollutant": round(initial_state[0], 4),
            "Current": round(current_val, 3),
            "Efficiency": round(eff, 2),
            "Power": round(power_mw, 2),
            "Spikes": round(spike_rate, 2)
        })
        current_val = max(0.1, current_val - 0.005)

    print(f"{'Time':<8} | {'Pollutant':<10} | {'Current':<8} | {'Efficiency':<10} | {'Power':<8} | {'Spikes':<8}")
    print("-" * 75)
    for row in results[::17][:6]:
        print(f"{row['Time']:<8} | {row['Pollutant']:<10} | {row['Current']:<8} | {row['Efficiency']:<10} | {row['Power']:<8} | {row['Spikes']:<8}")

if __name__ == "__main__":
    simulate_bnedc_system()