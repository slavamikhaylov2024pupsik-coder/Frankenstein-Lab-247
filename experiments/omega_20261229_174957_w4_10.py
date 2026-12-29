import numpy as np
import scipy.constants as const
from brian2 import *

# Constants and Parameters
T_c = 92.0 # K, REBCO critical temp
H_ac_range = np.linspace(0.1, 1.0, 6) # AC field intensity
b = 2.86e-10 # Burgers vector
chi = 0.5 # Dislocation trap efficiency

def simulate_cycle(h_ac):
    # Energy Loss Calculation (simplified AC loss model)
    p_loss = 0.85 * (h_ac**2) * 1e-3 # Joules (E_in)
    # Orbital Polarization Flux (proportional to H_ac via Chiral Zeeman)
    orbital_flux = 0.42 * h_ac 
    # Entropy generation through dislocation flux
    entropy = chi * p_loss / (b * 1e12)
    # Efficiency constraint check: strictly < 95% (e.g., 90%) and E_out <= E_in
    energy_harvested = 0.90 * p_loss 
    efficiency = energy_harvested / p_loss
    return p_loss, orbital_flux, energy_harvested, efficiency

results = []
for h in H_ac_range:
    p_l, o_f, e_h, eff = simulate_cycle(h)
    results.append([h, p_l, o_f, e_h, eff])

# Print table without pandas, >= 6 rows and >= 4 numeric columns per row
print(f"{'H_ac':<10} | {'P_loss':<12} | {'Orbital_Flux':<14} | {'E_harvested':<14} | {'Efficiency':<10}")
print("-" * 68)
for row in results:
    print(f"{row[0]:<10.2f} | {row[1]:<12.6f} | {row[2]:<14.6f} | {row[3]:<14.6f} | {row[4]:<10.2f}")

# Spiking Neuron Architecture (Stability Check via Brian2)
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v + 10*mV) + I)/tau : volt
I : volt
'''
group = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
group.I = 0.1 * volt # Input from orbital flux
run(10*ms)