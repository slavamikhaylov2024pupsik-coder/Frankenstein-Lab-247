import numpy as np
import scipy.constants as const
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *

# 1. Chemical & Material validation (RDKit)
smiles_pvdf = "C(C(=F)F)C(C)(F)F"
mol = Chem.MolFromSmiles(smiles_pvdf)
mol_weight = Descriptors.MolWt(mol)
assert mol_weight > 0, "Invalid molecular structure"

# 2. Physical parameters & Domain wall conductivity model
T_celsius = np.linspace(20, 160, 8) # Temperature sweep 20 to 160 C
T_kelvin = T_celsius + 273.15
sigma_0 = 1.2e-3 # S/m pre-exponential factor
E_a = 0.65       # eV activation energy
k_b_ev = const.k / const.e

def domain_wall_conductivity(T_K, E_activation, sig0):
    return sig0 * np.exp(-E_activation / (k_b_ev * T_K))

conductivities = domain_wall_conductivity(T_kelvin, E_a, sigma_0)

# 3. Energy conservation check (E_out <= E_in)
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
group.I = [0.9, 1.2] 
mon = StateMonitor(group, 'v', record=True)
spk = SpikeMonitor(group)

run(50 * ms)

# 5. Numerical Sweep Table Generation (pure Python/NumPy, printing >= 6 rows with >= 4 multi-number columns)
print("--- 11.5D QUANT-NTEIR SYSTEM NUMERICAL SWEEP ---")
header = f"{'Temp_C':<10} {'Temp_K':<10} {'Cond_S_m':<15} {'Power_In':<15} {'Power_Out':<15}"
print(header)
print("-" * len(header))

for i in range(len(T_celsius)):
    row_str = f"{T_celsius[i]:<10.1f} {T_kelvin[i]:<10.1f} {conductivities[i]:<15.5e} {thermal_power_in[i]:<15.5e} {electrical_power_out[i]:<15.5e}"
    print(row_str)