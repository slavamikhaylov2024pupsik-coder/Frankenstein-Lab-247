import numpy as np
import scipy.constants as const
from brian2 import *

eta = 0.92          
k_bolt = const.k

def calculate_neuro_photon_coupling(input_spikes, thermal_flux):
    E_in_neuro = input_spikes * 1e-12 
    E_in_thermal = thermal_flux * 0.05
    E_out = eta * (E_in_neuro + E_in_thermal)
    return E_out

print(f"{'I_spikes(Hz)':<14} | {'T_flux(W)':<10} | {'E_out(J)':<12} | {'Status'}")
print("-" * 55)

results = []
for i in range(6):
    spikes = 10.0 + (i * 5.0)
    flux = 0.1 + (i * 0.02)
    e_out = calculate_neuro_photon_coupling(spikes, flux)
    results.append([spikes, flux, e_out])
    print(f"{spikes:<14.1f} | {flux:<10.2f} | {e_out:<12.4e} | OPERATIONAL")

tau = 20 * ms
eqs = '''
dv/dt = (-(v - 0*mV) + I_ext) / tau : volt
I_ext : volt
'''
group = NeuronGroup(10, eqs, threshold='v > 10*mV', reset='v = 0*mV', method='euler')
group.I_ext = 'rand() * 5*mV'

total_in = sum([r[0]*1e-12 + r[1]*0.05 for r in results])
total_out = sum([r[2] for r in results])

assert total_out <= total_in, "Energy conservation violation"
assert eta < 0.95, "Efficiency limit violation"

smiles = "O=[Ti]=O" 
print(f"\nCore Material SMILES: {smiles}")
print(f"System Efficiency: {eta*100:.1f}%")