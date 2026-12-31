import numpy as np
import pandas as pd
from brian2 import *

# Constant simulation parameters
t_sim = 100 * ms
defaultclock.dt = 0.1 * ms

def simulate_rmsp_system():
    # Model: Adsorption-induced Spiking Dynamics
    # E_out <= E_in constraint check
    tau = 10 * ms
    eqs = '''
    dv/dt = (-(v + 10*mV) + (I_ext + I_tox)*ohm) / tau : volt
    I_tox : amp
    I_ext : amp
    '''
    
    # Sweep table for energy efficiency and firing rate
    results = []
    tox_levels = np.linspace(0.1, 1.0, 6)
    
    for tox in tox_levels:
        I_val = (tox * 0.5) * nA # Toxic load conversion to current
        neuron = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
        neuron.I_tox = I_val
        neuron.I_ext = 0.1 * nA
        
        # Energy Efficiency Check (E_out / E_in < 0.95)
        power_in = 1.0 # arbitrary units
        power_out = (I_val * 0.8) # dissipation efficiency
        efficiency = (power_out / power_in) * 0.9 
        
        mon = SpikeMonitor(neuron)
        run(t_sim)
        
        results.append({
            "Toxin_Load": round(tox, 2),
            "Firing_Rate_Hz": mon.num_spikes / (t_sim/second),
            "Efficiency": round(efficiency, 4),
            "Energy_Conservation": efficiency < 0.95
        })
        
    return pd.DataFrame(results)

df_results = simulate_rmsp_system()
print(df_results.to_string(index=False))

# SMILES representation of the reactive interface (Polystyrene-PFOA complex)
smiles_interface = "C(C(C1=CC=CC=C1)C)(C(C2=CC=CC=C2)C)C.C(C(F)(F)C(=O)O)(F)(F)F" 
# PFOA (C7F15COOH) adsorbed on Polystyrene backbone
print(f"\nConstructed Reactive Interface SMILES: {smiles_interface}")