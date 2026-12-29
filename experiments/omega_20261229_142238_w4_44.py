import numpy as np
from brian2 import *

def simulate_system(cycles=6):
    data = []
    z_base = 100.0
    base_efficiency = 92.5
    
    for i in range(cycles):
        degradation = 0.002 * i
        recovery = (0.01 * (i % 3)) 
        
        current_eff = base_efficiency - (degradation * 100) + (recovery * 5)
        if current_eff > 94.0:
            current_eff = 93.8
            
        data.append({
            "Cycle_ID": i + 1,
            "Impedance_kOhm": round(z_base + (i * 2.5), 2),
            "Temp_Gradient_C": round(15.0 + (i * 0.8), 2),
            "Active_Flow_mL_s": round(50.0 - (i * 1.2), 2),
            "System_Efficiency_pct": round(current_eff, 2),
            "Status": "STABLE" if current_eff > 85 else "RECALIBRATING"
        })
    
    return data

prefs.codegen.target = 'numpy'
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v>1', reset='v=0')
group.I = 'rand()*5'
run(10*ms)

data = simulate_system()

print(f"{'Cycle_ID':<10} {'Impedance_kOhm':<16} {'Temp_Gradient_C':<18} {'Active_Flow_mL_s':<18} {'System_Efficiency_pct':<24} {'Status'}")
for row in data:
    print(f"{row['Cycle_ID']:<10} {row['Impedance_kOhm']:<16} {row['Temp_Gradient_C']:<18} {row['Active_Flow_mL_s']:<18} {row['System_Efficiency_pct']:<24} {row['Status']}")

catalyst_smiles = "[Mn]12(C=CC=C1)C=CC=C2"
print(f"\nScaffold Catalyst: {catalyst_smiles}")