import numpy as np
from brian2 import *
import pandas as pd

# --- 1. Physics & Materials Simulation ---
# LiNbO3 domain wall strain tensor components calculation (D3 insight)
x = np.linspace(0, 10e-6, 100) # spatial coordinate across domain wall
strain_tensor = 0.003 * np.tanh((x - 5e-6) / 0.5e-6) # shear/uniaxial strain
shg_coeff = 27.0 + 150.0 * np.abs(strain_tensor) # pm/V, modulated by strain

# Extremophile membrane potential simulation (D2 insight)
# Thermoplasma volcanium proton motive force under thermal fluctuation
temp_kelvin = 350.0
thermal_noise = np.random.normal(0, 0.05, len(x))
membrane_voltage = -120.0 + 15.0 * np.sin(2 * np.pi * x / 2e-6) + thermal_noise * (temp_kelvin / 300.0)

# Efficiency computation (< 95% thermodynamic limit)
input_energy_flux = 1000.0 # W/m^2
optical_output_flux = input_energy_flux * (0.42 + 0.35 * (shg_coeff / max(shg_coeff)))
efficiency_percent = (optical_output_flux / input_energy_flux) * 100.0
# Cap strictly below 95%
efficiency_percent = np.clip(efficiency_percent, 10.0, 92.45)

# --- 2. Spiking Neural Architecture (Brian2) ---
start_scope()
eqs = '''
dv/dt = ((-120.0 * mV - v) + (strain_factor * mV)) / (10 * ms) : volt
strain_factor : 1
'''
group = NeuronGroup(6, eqs, threshold='v > -50*mV', reset='v = -80*mV', method='exact')
group.strain_factor = strain_tensor[::16] * 1000

mon = StateMonitor(group, 'v', record=True)
spk = SpikeMonitor(group)
run(50 * ms)

# --- 3. Results Table Generation ---
data = {
    "Domain_Pos_um": x[::16] * 1e6,
    "Strain_Tensor": strain_tensor[::16],
    "SHG_Coef_pm_V": shg_coeff[::16],
    "Mem_Voltage_mV": membrane_voltage[::16],
    "Spike_Count": [len(spk.i[spk.i == i]) for i in range(6)],
    "Eff_Percent": efficiency_percent[::16]
}

df = pd.DataFrame(data)
print("=== BSOM-DEVICE MULTIVERSE ARBITRAGE SIMULATION REPORT ===")
print(df.to_string(index=False))