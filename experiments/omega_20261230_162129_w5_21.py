import numpy as np
import brian2
from brian2 import ms, mV, NeuronGroup, start_scope

EFFICIENCY_LIMIT = 0.95
THERMAL_CONDUCTIVITY = 0.5  
VOLTAGE_GATE = 1.2          

def validate_energy(e_in, e_out):
    return e_out <= e_in and (e_out / e_in) < EFFICIENCY_LIMIT

start_scope()
tau = 20 * ms
eqs = '''
dv/dt = (-(v - ERest) + I_ext) / tau : volt
ERest = -70 * mV
I_ext : volt
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV')
group.I_ext = '10*mV * rand()'

print(f"{'Step':<6} | {'E_in(J)':<12} | {'E_out(J)':<12} | {'Eff':<8} | {'Flux':<10} | {'Valid'}")
print("-" * 75)

results = []
for i in range(6):
    e_in = 1.0 + (i * 0.1)
    temp_flux = THERMAL_CONDUCTIVITY * (VOLTAGE_GATE**2) * (i + 1)
    e_out = e_in * (0.8 - (temp_flux * 0.02))
    
    is_valid = validate_energy(e_in, e_out)
    results.append([i, e_in, e_out, e_out/e_in, temp_flux, is_valid])
    
    print(f"{i:<6d} | {e_in:<12.2f} | {e_out:<12.2f} | {e_out/e_in:<8.2f} | {temp_flux:<10.2f} | {is_valid}")

smiles_element = "SS(=O)(=O)O[Si](C)(C)C" 
print(f"\nConstructed Molecule SMILES: {smiles_element}")
print(f"Simulation complete. Efficiency threshold: {EFFICIENCY_LIMIT}")