import numpy as np
from brian2 import *
from rdkit import Chem

# Set Brian2 preference to numpy to avoid compilation dependencies
prefs.codegen.target = 'numpy'

# Parameters for Entropic Scaffold Cycle
t_steps = 100
degradation_rate = 0.042
metabolic_yield = 0.88
repair_efficiency = 0.72

def simulate_scaffold_cycle():
    data = []
    current_mass = 100.0
    for t in range(t_steps):
        loss = current_mass * degradation_rate
        gain = (loss * metabolic_yield) * repair_efficiency
        current_mass = current_mass - loss + gain
        
        if t % 20 == 0:
            data.append({
                "Time_Cycle": t,
                "Mass_KG": round(current_mass, 2),
                "Degradation_Rate": degradation_rate,
                "Net_Efficiency_Pct": round((gain/loss)*100, 2)
            })
    return data

def run_neural_monitor():
    # Use a local scope to prevent interference with previous runs
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = NeuronGroup(1, eqs, threshold='v > 1', reset='v = 0', method='euler')
    G.I = 1.5
    mon = SpikeMonitor(G)
    run(50*ms)
    return len(mon.t)

results = simulate_scaffold_cycle()

headers = ["Time_Cycle", "Mass_KG", "Degradation_Rate", "Net_Efficiency_Pct"]
print(f"{headers[0]:<12} {headers[1]:<10} {headers[2]:<18} {headers[3]:<18}")
print("-" * 60)
for row in results:
    print(f"{row['Time_Cycle']:<12} {row['Mass_KG']:<10} {row['Degradation_Rate']:<18} {row['Net_Efficiency_Pct']:<18}")

print(f"\nNeural_Spikes_Detected: {run_neural_monitor()}")

smiles = "O=C(OCC(=O)O)c1ccc(C(=O)O)cc1"
mol = Chem.MolFromSmiles(smiles)
if mol:
    print(f"Scaffold_SMILES: {smiles}")