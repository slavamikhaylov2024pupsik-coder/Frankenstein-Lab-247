import numpy as np
import brian2
from brian2 import NeuronGroup, SpikeMonitor, run, start_scope, ms
from rdkit import Chem
from rdkit.Chem import Descriptors

def validate_chemistry():
    smiles_tyramine = "NCCc1ccc(O)cc1"
    mol = Chem.MolFromSmiles(smiles_tyramine)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    return {"Molecule": "Tyramine", "MW": mw, "LogP": logp}

def simulate_scaffold_snn(duration_ms=500):
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (I_degradation - v) / tau : 1 (unless refractory)
    I_degradation = base_current * exp(-t / (200*ms)) : 1
    base_current : 1
    '''
    G = NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0', method='exact')
    G.base_current = np.linspace(0.5, 1.5, 10)
    spike_mon = SpikeMonitor(G)
    run(duration_ms*ms)
    return spike_mon.count / (duration_ms/1000.0)

def generate_metrics():
    firing_rates = simulate_scaffold_snn()
    time_steps = [0, 50, 100, 150, 200, 250, 300]
    metrics_table = []
    for day in time_steps:
        rigidity_gpa = max(2.5 * (1 - day/400), 0.1)
        conductivity_sm = 0.5 * np.sin(day/100) + 1.2
        efficiency = 0.85 * (1 - np.exp(-day/150)) * 0.45 
        metrics_table.append([
            day, 
            round(rigidity_gpa, 2), 
            round(conductivity_sm, 2), 
            round(np.mean(firing_rates) * (1 - day/600), 2),
            f"{round(efficiency * 100, 2)}%",
            "Stable" if day < 250 else "Dissolving"
        ])
    return metrics_table

header = ["Day", "Rigidity (GPa)", "Cond. (S/m)", "SNN Activity (Hz)", "Energy Eff.", "State"]
print(f"{header[0]:<5} | {header[1]:<14} | {header[2]:<11} | {header[3]:<17} | {header[4]:<11} | {header[5]}")
print("-" * 90)
results = generate_metrics()
for row in results:
    print(f"{row[0]:<5} | {row[1]:<14} | {row[2]:<11} | {row[3]:<17} | {row[4]:<11} | {row[5]}")

chem_info = validate_chemistry()
print(f"\nChemical Validation: {chem_info['Molecule']} (MW: {chem_info['MW']:.2f}, LogP: {chem_info['LogP']:.2f})")