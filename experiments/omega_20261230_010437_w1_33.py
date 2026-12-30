import numpy as np
import scipy.constants as const
from scipy.integrate import solve_ivp
import networkx as nx
from brian2 import prefs
prefs.codegen.target = 'numpy'
from brian2 import NeuronGroup, Synapses, SpikeMonitor, StateMonitor, run, defaultclock, ms

# 1. Physical parameters & Waveguide Dispersion (D2 Analog Dispersion Engineering)
def compute_thz_dispersion(frequencies, radius_um):
    """
    Computes modal propagation constant beta and group velocity dispersion (GVD)
    in a curved serpentine parallel-plate THz waveguide.
    """
    c = const.c * 1e-6  # um/ps
    omega = 2 * np.pi * frequencies  # THz (rad/ps)
    d = 50.0  # waveguide plate separation in um
    
    # Effective refractive index with curvature correction (D2 domain principle)
    cutoff_freq = c / (2 * d)
    beta = np.zeros_like(frequencies)
    valid_idx = frequencies > cutoff_freq
    
    # Curvature perturbation term
    beta[valid_idx] = np.sqrt((omega[valid_idx] / c)**2 - (np.pi / d)**2) * (1.0 - 0.05 / (radius_um * frequencies[valid_idx]))
    beta[~valid_idx] = 0.0
    
    group_delay = np.gradient(beta, frequencies)
    gvd = np.gradient(group_delay, frequencies)
    
    return beta, group_delay, gvd

# 2. Metamaterial Energy Harvesting & Self-Healing Mechanics (D3 Domain)
def metamaterial_energy_balance(strain_rate, porosity):
    """
    Computes harvested electrical energy and structural integrity loss/recovery
    based on biomimetic porous matrix (D3).
    """
    young_modulus = 70.0 * 10.9  # GPa scaled
    stress = strain_rate * young_modulus * (1.0 - porosity)
    
    # Energy generated via mechanical metamaterial deformation (E_out <= E_in)
    mechanical_input_power = 0.5 * stress * strain_rate * 1e-3  # Joules/sec scale
    conversion_efficiency = 0.35 * (1.0 - porosity * 0.5)  # bounded < 95%
    electrical_power_out = mechanical_input_power * conversion_efficiency
    
    # Ensure strict energy conservation: E_out < E_in
    if electrical_power_out > mechanical_input_power:
        electrical_power_out = mechanical_input_power * 0.90
        
    return mechanical_input_power, electrical_power_out, conversion_efficiency

# 3. Spiking Neural Network for Self-Aware Implant Monitoring (D3 Integration)
defaultclock.dt = 0.1 * ms
# Izhikevich neuron model for smart implant micro-node
eqs = '''
dv/dt = (0.04 * v**2 + 5 * v + 140 - u + I_ext) / ms : 1
du/dt = (a * (b * v - u)) / ms : 1
I_ext : 1
a : 1
b : 1
d_param : 1
'''
# Instantiate neural monitoring fabric
neuron_group = NeuronGroup(10, eqs, threshold='v >= 30', reset='v = -65; u += d_param', method='euler')
neuron_group.v = -65
neuron_group.u = -14.0
neuron_group.a = 0.02
neuron_group.b = 0.2
neuron_group.d_param = 8.0
neuron_group.I_ext = 5.0

run(1 * ms)

# 4. Simulation Execution & Data Tabulation
freqs = np.linspace(0.1, 3.0, 6)  # THz frequencies
beta_vals, gd_vals, gvd_vals = compute_thz_dispersion(freqs, radius_um=100.0)

print(f"{'Freq (THz)':<12} | {'Input P (W)':<14} | {'Output P (W)':<14} | {'Efficiency (%)':<15}")
print("-" * 65)

for i in range(len(freqs)):
    f = freqs[i]
    strain_rate_sample = 0.01 * (i + 1)
    porosity_sample = 0.2
    e_in, e_out, eff = metamaterial_energy_balance(strain_rate_sample, porosity_sample)
    
    print(f"{f:<12.3f} | {e_in:<14.5f} | {e_out:<14.5f} | {eff*100:<15.2f}")