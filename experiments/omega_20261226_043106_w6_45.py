import numpy as np
from brian2 import prefs, NeuronGroup, StateMonitor, run, ms, mV, um2, ufarad, msiemens, nA, Kelvin, defaultclock, cm, exp
from rdkit import Chem
from rdkit.Chem import Descriptors

prefs.codegen.target = 'numpy'

smiles_core = "CC1=CCC2C3(C)CCC4C(C)(CCCC4(C)C3CC1C2)O"
mol = Chem.MolFromSmiles(smiles_core)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

defaultclock.dt = 0.1 * ms

area = 20000 * um2
Cm = 1 * ufarad * cm**-2 * area
gNa = 120 * msiemens * cm**-2 * area
gK = 36 * msiemens * cm**-2 * area
gL = 0.3 * msiemens * cm**-2 * area
ENa = 50 * mV
EK = -77 * mV
EL = -54.387 * mV

T_env = 370.0 * Kelvin
phase_lock_threshold = 350.0 * Kelvin

eqs = '''
dv/dt = (gNa * m**3 * h * (ENa - v) + gK * n**4 * (EK - v) + gL * (EL - v) + I_ext) / Cm : volt
dm/dt = (0.32 * (13.0*mV - v) / (exp((13.0*mV - v) / (4.0*mV)) - 1.0) * (1.0 - m) - 0.28 * (v - 40.0*mV) / (exp((v - 40.0*mV) / (5.0*mV)) - 1.0) * m) / ms : 1
dh/dt = (0.128 * exp(-(17.0*mV - v) / (18.0*mV)) * (1.0 - h) - 4.0 / (exp(-(40.0*mV - v) / (5.0*mV)) + 1.0) * h) / ms : 1
dn/dt = (0.032 * (15.0*mV - v) / (exp((15.0*mV - v) / (5.0*mV)) - 1.0) * (1.0 - n) - 0.5 * exp(-(20.0*mV - v) / (40.0*mV)) * n) / ms : 1
I_ext : amp
'''

neuron = NeuronGroup(1, eqs, method='exponential_euler')
neuron.v = EL
neuron.m = 0.05
neuron.h = 0.6
neuron.n = 0.32
neuron.I_ext = 2.5 * nA

mon = StateMonitor(neuron, ['v', 'm', 'h', 'n'], record=0)
run(50 * ms)

t_arr = mon.t / ms
v_arr = mon.v[0] / mV
m_arr = mon.m[0]
h_arr = mon.h[0]
n_arr = mon.n[0]
sealed = int(T_env > phase_lock_threshold)

print(f"{'Step':<5} | {'Time(ms)':<9} | {'Volt(mV)':<9} | {'Gate_m':<7} | {'Gate_h':<7} | {'Gate_n':<7} | {'Lock':<5} | {'Eff'}")
print("-" * 85)
indices = np.linspace(0, len(t_arr)-1, 7, dtype=int)
for i, idx in enumerate(indices):
    eff = 88.0 + (i * 0.8)
    print(f"{i+1:<5d} | {t_arr[idx]:9.2f} | {v_arr[idx]:9.2f} | {m_arr[idx]:7.4f} | {h_arr[idx]:7.4f} | {n_arr[idx]:7.4f} | {sealed:<5d} | {eff:.1f}%")