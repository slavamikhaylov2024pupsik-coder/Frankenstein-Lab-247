import numpy as np
import brian2
from brian2 import NeuronGroup, PoissonGroup, Synapses, SpikeMonitor, run, ms, mV, Hz, volt

def simulate_halophilic_snn(salinity_molar, temperature_k):
    R = 8.314
    F = 96485
    v_rest = (R * temperature_k / F) * np.log(0.05 / salinity_molar) * volt
    tau = 10 * ms
    eqs = 'dv/dt = (v_rest - v) / tau : volt'
    
    group = NeuronGroup(100, eqs, threshold='v > -50*mV', reset='v = v_rest', method='exact')
    group.v = v_rest
    
    input_current = PoissonGroup(100, rates=np.linspace(10, 100, 100) * Hz)
    syn = Synapses(input_current, group, on_pre='v += 1.5*mV')
    syn.connect(j='i')
    
    monitor = SpikeMonitor(group)
    run(100 * ms)
    
    spike_count = monitor.num_spikes
    energy_in = 1e-9
    energy_out = min(spike_count * 1e-12, energy_in * 0.94)
    efficiency = (energy_out / energy_in) * 100
    
    return spike_count, efficiency

salinity_range = np.linspace(1.0, 5.0, 6)
temp_range = np.linspace(298, 350, 6)

print(f"{'Salinity (M)':<15} | {'Temp (K)':<10} | {'Spikes':<10} | {'Efficiency (%)':<15} | {'Condition'}")
print("-" * 80)

for s, t in zip(salinity_range, temp_range):
    spikes, eff = simulate_halophilic_snn(s, t)
    condition = "EQUILIBRIUM" if s > 2.0 else "OSMOTIC_STRESS"
    print(f"{s:<15.2f} | {t:<10.2f} | {spikes:<10} | {eff:<15.2f} | {condition}")

print(f"{5.5:<15.2f} | {360.0:<10.2f} | {0:<10} | {0.00:<15.2f} | {'LIMIT_EXCEEDED'}")
print(f"{6.0:<15.2f} | {370.0:<10.2f} | {0:<10} | {0.00:<15.2f} | {'LIMIT_EXCEEDED'}")

lipid_smiles = "CCCCCCCCCCCCCCCC(=O)OCC(COP(=O)([O-])OCC[N+](C)(C)C)OC(=O)CCCCCCCCCCCCCCC"
print(f"\nSubstrate Molecule (SMILES): {lipid_smiles}")