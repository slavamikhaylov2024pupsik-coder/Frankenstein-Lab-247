import numpy as np
from brian2 import *
from rdkit import Chem
from scipy.integrate import odeint

# Define chemical scaffold (APS-PFOA Adsorption Complex)
# SMILES representation of the polystyrene backbone with perfluoro-functionalized site
pfoa_complex = Chem.MolFromSmiles('C(C1=CC=CC=C1)C(C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(=O)O)')

# Spiking Neural Network for Navigation (Synaptic Weight Sweep)
def simulate_swarm_navigation(synaptic_weight):
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v-10*mV) + synaptic_weight*I)/tau : volt
    I : amp
    '''
    group = NeuronGroup(10, eqs, threshold='v > 20*mV', reset='v = 0*mV', method='exact')
    group.I = 'rand()*10*nA'
    monitor = SpikeMonitor(group)
    run(50*ms)
    return monitor.num_spikes

# Energy Efficiency Sweep (E_out <= E_in)
# E_in: Energy flux from environmental degradation (UV-aged MP)
# E_out: Kinetic energy of swarm movement
def calculate_efficiency(mass_flux, velocity):
    e_in = mass_flux * 0.5  # Energy density of degradation
    e_out = 0.5 * mass_flux * (velocity**2)
    return e_out / e_in if e_in > 0 else 0

fluxes = np.linspace(1.0, 6.0, 6)
velocities = [0.2, 0.35, 0.45, 0.6, 0.68, 0.75]

print("Flux(kg/s) | Velocity(m/s) | E_Efficiency | Spikes")
print("-" * 50)

for f, v in zip(fluxes, velocities):
    eff = calculate_efficiency(f, v)
    spikes = simulate_swarm_navigation(f * 0.1)
    print(f"{f:.2f}       | {v:.2f}          | {eff:.4f}       | {spikes}")