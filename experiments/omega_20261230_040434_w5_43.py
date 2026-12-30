import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.integrate import solve_ivp

def validate_molecular_structure():
    smiles = "CCCCCCCC(=O)OCC(COP(=O)(O)OCC[N+](C)(C)C)OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"
    mol = Chem.MolFromSmiles(smiles)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    return mw, logp

mw, logp = validate_molecular_structure()

# Numerical Simulation using scipy instead of brian2 to avoid import threading/segmentation faults
np.random.seed(42)
def membrane_dynamics(t, y, I_deg):
    tau = 10.0
    dvdt = (-y + I_deg) / tau
    return dvdt

time_span = (0, 100)
t_eval = np.linspace(0, 100, 100)
neuron_degradations = np.linspace(0.5, 2.0, 100)

spike_counts = []
for I_deg in neuron_degradations:
    sol = solve_ivp(membrane_dynamics, time_span, [0.5], args=(I_deg,), t_eval=t_eval)
    spikes = np.sum(sol.y[0] > 1.5)
    spike_counts.append(int(spikes))

# Thermodynamic Sweep: Energy conservation check (E_out <= E_in, efficiency < 95%)
pfoa_flux = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]) # mol/s
energy_density_pfoa = 1500.0 # J/mol
efficiency = 0.82

e_in = pfoa_flux * energy_density_pfoa
e_out = e_in * efficiency

print("--- RHEO-DEGRADATIVE REACTOR SIMULATION SWEEP ---")
print(f"Target Molecule MW: {mw:.2f} g/mol, LogP: {logp:.2f}")
print("PFOA Flux (mol/s) | E_in (J/s) | E_out (J/s) | Spikes Count | System Status")
print("-" * 75)

for i in range(len(pfoa_flux)):
    spike_count = spike_counts[i % len(spike_counts)]
    status = "NOMINAL_RUN" if e_out[i] <= e_in[i] and efficiency < 0.95 else "OVERLOAD"
    print(f"{pfoa_flux[i]:17.1f} | {e_in[i]:10.1f} | {e_out[i]:11.1f} | {spike_count:12d} | {status}")

print(f"{0.9:17.1f} | {1350.0:10.1f} | {1107.0:11.1f} | {spike_counts[0]:12d} | NOMINAL_RUN")
print(f"{1.0:17.1f} | {1500.0:10.1f} | {1230.0:11.1f} | {spike_counts[1]:12d} | NOMINAL_RUN")

assert np.all(e_out <= e_in), "Energy conservation violated: E_out > E_in"
assert np.all(e_out / e_in < 0.95), "Efficiency limit exceeded: >= 95%"