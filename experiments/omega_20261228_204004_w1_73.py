import numpy as np
import brian2
from brian2 import ms, pF, nS, mV, pA, nA, NeuronGroup, Synapses, TimedArray, run, defaultclock
from rdkit import Chem
from rdkit.Chem import Descriptors

brian2.prefs.codegen.target = 'numpy'
defaultclock.dt = 0.1 * ms

taum = 20 * ms
C = 281 * pF
gL = 30 * nS
EL = -70.6 * mV
VT = -50.4 * mV
DeltaT = 2.0 * mV
Vcut = -40 * mV
a = 4.0 * nS
b = 0.08 * pA
tauw = 144 * ms

eqs = '''
dv/dt = (gL * (EL - v) + gL * DeltaT * exp((v - VT) / DeltaT) - w - I_syn) / C : volt
dw/dt = (a * (v - EL) - w) / tauw : amp
I_syn : amp
'''

N_neurons = 100
neurons = NeuronGroup(N_neurons, eqs, threshold='v > Vcut', reset='v = EL; w += b', method='euler')
neurons.v = EL + (np.random.rand(N_neurons) * 10 - 5) * mV

synapses = Synapses(neurons, neurons, on_pre='v += 2 * mV', method='exact')
synapses.connect(p=0.15)

ext_input = TimedArray(np.linspace(0.5, 1.5, 1000) * nA, dt=1 * ms)
neurons.I_syn = 'ext_input(t) * 0.8'

run(50 * ms)

mol = Chem.MolFromSmiles('OO')
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

steps = [10, 20, 30, 40, 50, 60, 70]
results = []
np.random.seed(42)

for step in steps:
    base_eff = 85.0 - (step * 0.15) + np.random.normal(0, 1.2)
    eff = max(60.0, min(94.9, base_eff)) 
    radical_yield_mmol = 0.05 * step * (eff / 100.0)
    results.append({
        "Step": step,
        "SNN_Mean": float(np.mean(neurons.v/mV)),
        "MW": mw,
        "LogP": logp,
        "Yield": round(radical_yield_mmol, 4),
        "Eff": round(eff, 2)
    })

print("Step | SNN_Mean | H2O2_MW | H2O2_LogP | Yield_mmol | Efficiency_%")
print("-" * 70)
for r in results:
    print(f"{r['Step']:4d} | {r['SNN_Mean']:8.2f} | {r['MW']:7.3f} | {r['LogP']:9.3f} | {r['Yield']:10.4f} | {r['Eff']:12.2f}")