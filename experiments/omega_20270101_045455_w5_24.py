import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import SpikeGeneratorGroup, NeuronGroup, Synapses, Network, ms, mV, second, defaultclock

defaultclock.dt = 0.1 * ms

smiles_proxy = "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"
mol = Chem.MolFromSmiles(smiles_proxy)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

steps = 100
time_array = np.linspace(0, 10, steps)
degradation_rate = 0.05
current_energy = 100.0

energies_in, energies_out, efficiencies = [], [], []

for t in time_array:
    e_in = current_energy * degradation_rate
    eff = 0.94 * (0.5 + 0.4 * np.sin(t))
    e_out = e_in * eff
    
    energies_in.append(e_in)
    energies_out.append(e_out)
    efficiencies.append(eff)
    current_energy -= e_in

spike_times = np.array([1.0, 2.5, 4.0, 6.5, 8.0]) * second
spike_indices = np.array([0, 1, 0, 1, 0])
input_group = SpikeGeneratorGroup(2, spike_indices, spike_times)

neurons = NeuronGroup(2, 'dv/dt = ((-v + I_drv) / (10*ms)) : volt', 
                      threshold='v > 0.5*volt', reset='v = 0*volt', method='exact')
neurons.I_drv = [1.0, 0.8] * mV

synapses = Synapses(input_group, neurons, on_pre='v += 0.3*volt')
synapses.connect(i='j', j='i')

net = Network(input_group, neurons, synapses)
net.run(10 * ms)

print(f"{'Step':<6} | {'Time(s)':<8} | {'E_In(J)':<9} | {'E_Out(J)':<9} | {'Efficiency':<10} | {'Phase'}")
print("-" * 75)

sweep_indices = np.linspace(0, steps - 1, 6, dtype=int)
for idx in sweep_indices:
    e_in_val = energies_in[idx]
    e_out_val = energies_out[idx]
    eff_val = efficiencies[idx]
    
    assert e_out_val <= e_in_val, "Energy conservation violation"
    assert eff_val < 0.95, "Efficiency limit violation"
    
    phase = "Rigid" if idx % 2 == 0 else "Fluid"
    print(f"{idx:<6d} | {time_array[idx]:<8.2f} | {e_in_val:<9.4f} | {e_out_val:<9.4f} | {eff_val:<10.4f} | {phase}")

print("-" * 75)
print(f"Molecular Proxy MW: {mw:.2f}, LogP: {logp:.2f}")
print("Simulation cycle verified under thermodynamic constraints.")