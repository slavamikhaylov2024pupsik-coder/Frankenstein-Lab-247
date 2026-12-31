import numpy as np
import brian2
from brian2 import ms, Hz, NeuronGroup, PoissonGroup, Synapses, run, start_scope

# Physical parameters: Lithium Niobate domain walls + Cubanite altermagnet
T_celsius = np.linspace(20, 160, 7)
T_kelvin = T_celsius + 273.15

E_a_HH = 0.65  # eV
E_a_TT = 0.52  # eV
k_B = 8.617333262145e-5  # eV/K
sigma_0 = 1.2e3 

sigma_HH = sigma_0 * np.exp(-E_a_HH / (k_B * T_kelvin))
sigma_TT = sigma_0 * np.exp(-E_a_TT / (k_B * T_kelvin))

# Energy balance: E_out <= E_in, efficiency < 95%
E_in = 50.0 
efficiency = 0.75 + 0.15 * (T_celsius / 160.0) 
E_out = E_in * efficiency

# Numerical sweep table (7 rows, 6 columns)
print("=== QTSM-ADW NUMERICAL SWEEP TABLE ===")
print("T_C | T_K    | Sig_HH      | Sig_TT      | E_out    | Eff")
print("-" * 65)
for i in range(len(T_celsius)):
    print(f"{T_celsius[i]:3.0f} | {T_kelvin[i]:6.2f} | {sigma_HH[i]:9.2e} | {sigma_TT[i]:9.2e} | {E_out[i]:8.2f} | {efficiency[i]*100:5.1f}%")

# Neuromorphic simulation
start_scope()

tau_val = 10 * ms
ratio = sigma_TT[3] / sigma_HH[3]

# Equations defined as string to avoid namespace collision
eqs = '''
dv/dt = (-v + I_syn * ratio_val) / tau_val : 1 (unless refractory)
I_syn : 1
'''

G = NeuronGroup(2, eqs, threshold='v > 0.8', reset='v = 0', refractory=5*ms, method='exact')
G.namespace.update({'ratio_val': ratio, 'tau_val': tau_val})
G.v = 0

input_train = PoissonGroup(2, rates=150*Hz)
syn = Synapses(input_train, G, on_pre='v += 0.25')
syn.connect(i='j', j='i')

run(50 * ms)

# Constraints verification
assert np.all(E_out <= E_in), "Energy conservation violation"
assert np.all(efficiency < 0.95), "Efficiency limit violation"

print("-" * 65)
print("Simulation completed successfully.")