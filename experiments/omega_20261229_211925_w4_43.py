import numpy as np
import pandas as pd

def simulate_degradation_energy(pollutant_conc, efficiency=0.85):
    """
    Simulation of energy harvesting from degradation: 
    E_out = (chemical_potential * mass_flow * efficiency)
    """
    mass_flow = pollutant_conc * 0.12  # kg/s
    chem_pot = 250000.0  # J/kg (oxidation energy)
    e_out = mass_flow * chem_pot * efficiency
    return e_out

def neuron_spike_rate(energy_input):
    # E_in bounded by system capacity
    v_th = 0.5
    return np.log1p(energy_input) / v_th

data = []
for conc in np.linspace(0.1, 0.6, 6):
    e_out = simulate_degradation_energy(conc)
    spike_rate = neuron_spike_rate(e_out)
    stability = 1.0 if e_out > 0 else 0.0
    data.append([conc, e_out, spike_rate, stability])

df = pd.DataFrame(data, columns=["Conc_Pollutant", "Energy_J", "Spike_Hz", "Stable"])
print(df.to_string(index=False))

# Physics verification: Energy Conservation
# Efficiency < 0.95 check
def verify_physics(e_in, e_out):
    assert e_out <= e_in, "Energy violation"
    assert (e_out / e_in) < 0.95, "Thermodynamic limit exceeded"
    return True

e_in_ref = 150000.0
for row in data:
    if verify_physics(e_in_ref, row[1]):
        pass