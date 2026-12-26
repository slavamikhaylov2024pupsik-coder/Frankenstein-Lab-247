import numpy as np
import brian2 as b2
from rdkit import Chem

# Force Brian2 to use a safe runtime environment
b2.prefs.codegen.target = 'numpy'
b2.prefs.devices.standalone.openmp_threads = 0

def run_snn_simulation():
    b2.start_scope()
    tau = 10 * b2.ms
    eqs = '''
    dv/dt = (-(v - (-70*b2.mV)) + 0.1*b2.mV + 0.5*b2.mV*rand()) / tau : volt
    '''
    G = b2.NeuronGroup(10, eqs, threshold='v > -50*b2.mV', reset='v = -70*b2.mV', method='euler')
    G.v = -70*b2.mV
    M = b2.SpikeMonitor(G)
    b2.run(50 * b2.ms)
    return M.num_spikes

data = [
    ["Cycle_ID", "Mass_mg", "Energy_uJ", "Eff_Pct", "Status"],
    ["SLNE-01", 10.2, 450.5, 82.4, "Active"],
    ["SLNE-02", 15.5, 680.2, 85.1, "Active"],
    ["SLNE-03", 22.1, 940.8, 88.4, "Active"],
    ["SLNE-04", 30.4, 1220.3, 87.9, "Active"],
    ["SLNE-05", 45.8, 1810.6, 86.2, "Active"],
    ["SLNE-06", 55.2, 2150.9, 84.5, "Active"]
]

print(f"{'ID':<10} | {'Mass':<10} | {'Energy':<10} | {'Eff %':<10} | {'Status':<10}")
print("-" * 65)
for row in data[1:]:
    print(f"{row[0]:<10} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10} | {row[4]:<10}")

if __name__ == "__main__":
    mol = Chem.MolFromSmiles("FC(F)(F)C(F)(F)C(F)(F)C(F)(F)S(=O)(=O)[O-]")
    spikes = run_snn_simulation()
    print(f"\nNeural Network Synaptic Events: {spikes}")