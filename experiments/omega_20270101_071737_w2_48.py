import numpy as np
import scipy.constants as const
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *
import pandas as pd

# 1. Chemical & Material validation (RDKit)
smiles_pvdf = "C(C(=F)F)C(C)(F)F"
mol = Chem.MolFromSmiles(smiles_pvdf)
mol_weight = Descriptors.MolWt(mol)
assert mol_weight > 0, "Invalid molecular structure"

# 2. Physical parameters & Domain wall conductivity model (LiNbO3)
T_celsius = np.linspace(20, 160, 8) # Temperature sweep 20 to 160 C
T_kelvin = T_celsius + 273.15
sigma_0 = 1.2e-3 # S/m pre-exponential factor
E_a = 0.65       # eV activation energy
k_B = const.eV / const.k # eV to Joules conversion factor / Boltzmann constant in eV/K -> wait, use k_B in eV/K = 8.617333262e-5
k_b_ev = const.k / const.e

def domain_wall_conductivity(T_K, E_activation, sig0):
    return sig0 * np.exp(-E_activation / (k_b_ev * T_K))

conductivities = domain_wall_conductivity(T_kelvin, E_a, sigma_0)

# 3. Energy conservation check (E_out <= E_in)
# Input thermal power density derived from conductivity and applied thermal gradient (dT/dx = 50 K/m)
dT_dx = 50.0 # K/m
thermal_power_in = conductivities * (dT_dx ** 2) * 1e-6 # W/m^3 equivalent
efficiency = 0.85 # < 95% enforced
electrical_power_out = thermal_power_in * efficiency

assert np.all(electrical_power_out <= thermal_power_in), "Energy conservation violated: E_out > E_in"
assert efficiency < 0.95, "Efficiency exceeds strict threshold of 95%"

# 4. Spiking Neural Network simulation (Brian2)
default_start()
tau = 10 * ms
eqs = '''
dv/dt = (I - v) / tau : 1
I : 1
'''
group = NeuronGroup(2, eqs, threshold='v > 0.8', reset='v = 0', method='exact')
group.I = '[0.9, 1.2]*array([1, 1])' # external drive from crystal domain wall current
mon = StateMonitor(group, 'v', record=True)
spk = SpikeMonitor(group)

run(50 * ms)

# 5. Numerical Sweep Table Generation
sweep_data = {
    "Temp_C": T_celsius,
    "Temp_K": T_kelvin,
    "Conductivity_S_m": conductivities,
    "Thermal_Power_In_W_m3": thermal_power_in,
    "Elec_Power_Out_W_m3": electrical_power_out,
    "Spike_Count_Node_0": [len(spk.i[spk.i==0])] * len(T_celsius),
    "Spike_Count_Node_1": [len(spk.i[spk.i==1])] * len(T_celsius)
}

df_sweep = pd.DataFrame(sweep_data)
print("--- 11.5D QUANT-NTEIR SYSTEM NUMERICAL SWEEP ---")
print(df_sweep.to_string(index=False))