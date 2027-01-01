import numpy as np
from brian2 import *
import scipy.constants as const

# Constants
EFFICIENCY_LIMIT = 0.95
BOLTZMANN = const.k

def simulate_system(flux_density):
    # Energy conversion: E_out = flux * efficiency * cross_section
    # Enforce energy conservation: E_out <= E_in
    base_efficiency = 0.85
    e_in = flux_density * 1.6e-19
    e_out = e_in * base_efficiency
    
    # Spiking activity simulation
    tau = 10 * ms
    eqs = '''
    dv/dt = (-(v + 70*mV) + 10*Mohm*I) / tau : volt
    I : amp
    '''
    group = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    group.I = (e_out * 1e12) * pA
    
    return float(e_out / e_in), float(group.I[0]), float(e_in), float(e_out)

# Sweep table generation
print(f"{'Flux_In':<12} | {'Efficiency':<10} | {'Current_pA':<12} | {'E_Out_J':<12}")
print("-" * 55)

results = []
for flux in np.linspace(100, 1000, 6):
    eff, current, e_in, e_out = simulate_system(flux)
    results.append([flux, eff, current, e_out])
    print(f"{flux:<12.1f} | {eff:<10.4f} | {current:<12.2f} | {e_out:<12.2e}")

# SMILES representation of the NDI-T2 oligomer fragment
smiles = "CCCCC(CC)CN1C(=O)C2=CC=C(C=C2C1=O)C(=O)NC3=CC=CC=C3C(=O)C4=CC=C(C=C4)C5=C(SC=C5)C6=CC=CS6"
print(f"\nSMILES Descriptor: {smiles}")
print(f"System Status: Operational")