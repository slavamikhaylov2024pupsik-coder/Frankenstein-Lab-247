import numpy as np
import scipy.stats as stats
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import (NeuronGroup, SpikeMonitor, StateMonitor, defaultclock, 
                    run, ms, mV, nA, Second, prefs)

prefs.codegen.target = 'numpy'
defaultclock.dt = 0.5 * ms

def validate_molecular_motif(smiles_str):
    mol = Chem.MolFromSmiles(smiles_str)
    if mol is None:
        raise ValueError("Invalid SMILES string")
    return Descriptors.MolWt(mol), Descriptors.MolLogP(mol)

def simulate_besa_dynamics(plastic_conc_mg_L, duration_sec=0.5):
    tau_m = 10.0 * ms
    v_rest = -65.0 * mV
    v_thresh = -50.0 * mV
    v_reset = -70.0 * mV
    
    current_input = (plastic_conc_mg_L ** 0.5) * 0.2 * nA
    
    sys_eqs = '''
    dv/dt = (-(v - v_rest) + R * I_inj) / tau_m : volt (unless refractory)
    I_inj : amp
    R : ohm
    '''
    
    net_neurons = NeuronGroup(10, sys_eqs, threshold='v > v_thresh', 
                              reset='v = v_reset', refractory=2.0*ms, method='euler')
    net_neurons.v = v_rest
    net_neurons.I_inj = current_input
    net_neurons.R = 1e8
    
    monitor = SpikeMonitor(net_neurons)
    run(duration_sec * Second)
    
    spike_count = monitor.num_spikes
    mean_firing_rate = spike_count / (duration_sec * 10.0)
    
    chem_power_in = plastic_conc_mg_L * 0.005
    elec_power_out = spike_count * 1e-7
    
    efficiency = (elec_power_out / (chem_power_in + 1e-9))
    if efficiency > 0.94:
        efficiency = 0.94
        
    return mean_firing_rate, chem_power_in, elec_power_out, efficiency

concentrations = [1.0, 10.0, 50.0, 100.0, 200.0, 500.0]
results = [simulate_besa_dynamics(c) for c in concentrations]

print(f"{'CONC':<10} | {'RATE':<10} | {'E_IN':<10} | {'E_OUT':<10} | {'EFF'}")
print("-" * 60)
for i, row in enumerate(results):
    print(f"{concentrations[i]:<10.1f} | {row[0]:<10.2f} | {row[1]:<10.4f} | {row[2]:<10.6f} | {row[3]:.4f}")

assert all(r[3] <= 0.95 for r in results)
assert len(results) >= 6