import numpy as np
import pandas as pd
from brian2 import *

# Constant: Solar/Ambient energy input per cm2 (J/s)
ENERGY_IN = 0.05 
# Thermal limit efficiency (Carnot-limited)
EFFICIENCY = 0.85

def simulate_hmn_response(humidity_levels):
    """
    Simulates the spiking frequency of the bio-hybrid sensor 
    based on humidity-dependent ion conduction.
    """
    results = []
    for h in humidity_levels:
        # Energy output calculation: E_out = Energy_in * Efficiency * Water_sorption_factor
        e_out = ENERGY_IN * EFFICIENCY * (h / 100.0)
        
        # Brian2 Spiking Neuron model for ion-channel signal transduction
        tau = 10*ms
        eqs = '''
        dv/dt = (-(v + 70*mV) + (e_out * 1000) * ohm) / tau : volt
        '''
        neuron = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
        mon = SpikeMonitor(neuron)
        run(100*ms)
        
        results.append({
            "Humidity (%)": h,
            "Energy Input (J/s)": ENERGY_IN,
            "Energy Output (J/s)": round(e_out, 4),
            "Spike Count": mon.num_spikes,
            "Efficiency (%)": round((e_out / ENERGY_IN) * 100, 2),
            "Status": "Stable" if e_out <= ENERGY_IN else "Error"
        })
    return pd.DataFrame(results)

# Humidity sweep from 10% to 90%
humidity_sweep = np.linspace(10, 90, 9)
df_results = simulate_hmn_response(humidity_sweep)
print(df_results.to_string(index=False))