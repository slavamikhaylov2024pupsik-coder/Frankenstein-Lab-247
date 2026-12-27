import numpy as np
from brian2 import *

# Constants for the degradation-driven cycle
degradation_rate = 0.05 
energy_per_mol = 23000.0 
system_efficiency = 0.82

def simulate_neuro_cycle(steps=6):
    data = []
    start_scope()
    
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    group = NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='euler')
    
    for i in range(steps):
        chem_input = (degradation_rate * (1.1**i)) * energy_per_mol * system_efficiency
        group.I = chem_input / 1000.0
        
        efficiency = system_efficiency * (1 - (0.01 * i))
        power_out = chem_input * efficiency
        plastic_mass_lost = degradation_rate * (1.1**i) * 12.0
        
        data.append([i, round(chem_input, 2), round(power_out, 2), 
                     round(efficiency*100, 2), round(plastic_mass_lost, 4)])
    return data

results = simulate_neuro_cycle()

header = f"{'Cycle':<8} | {'Chem_Energy':<12} | {'Out_Power':<10} | {'Eff_Pct':<8} | {'Mass_Lost_g':<10}"
print(header)
print("-" * len(header))
for row in results:
    print(f"{row[0]:<8} | {row[1]:<12} | {row[2]:<10} | {row[3]:<8} | {row[4]:<10}")

smiles_interface = "CCCCCCCC(C(=O)O)CCCC"
print(f"\nActive Interface Molecule: {smiles_interface}")