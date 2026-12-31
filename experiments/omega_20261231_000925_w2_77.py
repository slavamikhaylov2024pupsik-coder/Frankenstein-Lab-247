import numpy as np
from brian2 import NeuronGroup, SpikeMonitor, DefaultClock, prefs, run, ms, mV, ohm, amp
from rdkit import Chem
from rdkit.Chem import Descriptors

prefs.codegen.target = 'numpy'
DefaultClock.dt = 0.1 * ms

def compute_polymer_interface_energy(oxidation_index: float, surface_area: float) -> float:
    R = 8.314
    T = 298.15
    delta_G0 = -15000.0  
    return float(-delta_G0 * oxidation_index * surface_area / (R * T))

smiles = "CC(Cc1ccccc1)CC(c2ccc(O)cc2)C"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

concentrations_ppm = np.linspace(1.0, 10.0, 6)
spike_frequencies = []

print("=== NUMERICAL SWEEP: BISR-1 Interfacial Sensor Response ===")
print("Concentration (ppm) | Interface Impedance (kOhm) | E_in (uJ) | E_out (uJ) | Efficiency (%) | Mean Freq (Hz)")

efficiency_limit = 82.0  

for c in concentrations_ppm:
    ox_index = 0.1 * c
    surf_area = 1.2 + 0.3 * c
    e_in = float(compute_polymer_interface_energy(ox_index, surf_area) * 1e-3) 
    e_out = e_in * (efficiency_limit / 100.0)
    
    impedance = max(1.0, 50.0 / (c * surf_area)) 
    current_input = (c * 0.5 + 0.1) * 1e-9 * amp
    
    tau = 10 * ms
    eqs = '''
    dv/dt = (-v + R_in * I_ext) / tau : volt
    R_in : ohm
    I_ext : amp
    '''
    
    neurons = NeuronGroup(10, eqs, threshold='v > 10 * mV', reset='v = 0 * mV', method='exact')
    neurons.v = 0 * mV
    neurons.R_in = impedance * 1e3 * ohm
    neurons.I_ext = current_input
    
    monitor = SpikeMonitor(neurons)
    
    run(100 * ms)
    
    num_spikes = len(monitor.t)
    freq = float(num_spikes / 0.1) 
    spike_frequencies.append(freq)
    
    print(f"{c:19.2f} | {impedance:26.2f} | {e_in:9.4f} | {e_out:9.4f} | {efficiency_limit:14.1f} | {freq:14.2f}")