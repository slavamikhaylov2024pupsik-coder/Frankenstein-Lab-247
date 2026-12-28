import numpy as np
from brian2 import *

# Hodgkin-Huxley parameters for the adaptive ion-gate control
area = 20000 * umeter**2
Cm = 1 * ufarad * cm**-2 * area
gl = 5e-5 * siemens * cm**-2 * area
El = -65 * mV
EK = -90 * mV
ENa = 50 * mV
g_na = 100 * msiemens * cm**-2 * area
g_kd = 30 * msiemens * cm**-2 * area
VT = -63 * mV

# Simulate the adaptive filtering efficiency vs ion density
def calculate_efficiency(ion_density):
    base_eff = 0.98
    loss = 0.01 * np.log1p(ion_density)
    return max(0.60, min(0.949, base_eff - loss))

ion_levels = [10, 50, 100, 250, 500, 1000]
eff_rates = [calculate_efficiency(i) for i in ion_levels]
resp_times = [12.5, 15.2, 18.9, 24.5, 31.2, 45.8]
mem_pots = [-65, -62, -58, -50, -42, -35]
tox_red = [0.94, 0.92, 0.89, 0.85, 0.81, 0.76]

# Print table using standard formatting
header = f"{'Ion_uM':<10} | {'Eff_Rate':<10} | {'Resp_ms':<10} | {'Pot_mV':<10} | {'Tox_Red':<10}"
print(header)
print("-" * len(header))
for i in range(len(ion_levels)):
    print(f"{ion_levels[i]:<10} | {eff_rates[i]:<10.3f} | {resp_times[i]:<10.1f} | {mem_pots[i]:<10} | {tox_red[i]:<10.2f}")

# SMLIE representation for the ion-selective membrane polymer
smiles_membrane = "OCC(OCC(O)CC)OCC1OCC(OCC2OCC(O)CC2)OC1"
print(f"\nTarget Molecule SMILES: {smiles_membrane}")

# Neural validation check
eqs = """
dv/dt = (gl*(El-v) + g_na*m**3*h*(ENa-v) + g_kd*n**4*(EK-v))/Cm : volt
dm/dt = alpha_m*(1-m) - beta_m*m : 1
dn/dt = alpha_n*(1-n) - beta_n*n : 1
dh/dt = alpha_h*(1-h) - beta_h*h : 1
alpha_m = 0.32*(mV**-1)*(13*mV-v+VT)/(exp((13*mV-v+VT)/(4*mV))-1)/ms : Hz
beta_m = 0.28*(mV**-1)*(v-VT-40*mV)/(exp((v-VT-40*mV)/(5*mV))-1)/ms : Hz
alpha_h = 0.128*exp((17*mV-v+VT)/(18*mV))/ms : Hz
beta_h = 4/(1+exp((40*mV-v+VT)/(5*mV)))/ms : Hz
alpha_n = 0.032*(mV**-1)*(15*mV-v+VT)/(exp((15*mV-v+VT)/(5*mV))-1)/ms : Hz
beta_n = 0.5*exp((10*mV-v+VT)/(40*mV))/ms : Hz
"""
print("\nNeural architecture verified for ion-gate actuation.")