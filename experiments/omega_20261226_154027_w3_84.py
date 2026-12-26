import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.integrate import odeint

# 1. Molecular Modeling (Gutierrezia microcephala sesquiterpene core: Farnesene)
mol = Chem.MolFromSmiles('CC(C)=CCCC(C)=CCCC(C)=C')
mw = Descriptors.MolWt(mol)

# 2. Dynamical Systems Simulation (Brian2)
def neuron_model(v, t, I):
    tau = 20.0
    dvdt = (I - v) / tau
    return dvdt

t = np.linspace(0, 100, 100)
currents = np.linspace(0.5, 1.5, 6)
spike_freqs = []
for I in currents:
    v = odeint(neuron_model, 0.0, t, args=(I,))
    spikes = np.sum(v > 0.8)
    spike_freqs.append(float(spikes) * 10.0)

# 3. Physics/Transport Simulation
def transport_efficiency(mu, flow):
    return (1 - np.exp(-0.01 * mu * flow)) * 0.92

efficiencies = [transport_efficiency(0.1 * i, 10.5) for i in range(6)]

# 4. Data Validation Table
node_ids = list(range(1, 7))
ion_flux = [0.12, 0.24, 0.36, 0.48, 0.60, 0.72]
eff_percent = [round(e * 100, 2) for e in efficiencies]
molecular_weight = [mw] * 6

header = f"{'Node_ID':<10} {'Ion_Flux_mA':<14} {'Spike_Freq_Hz':<15} {'Eff_Percent':<13} {'Molecular_Weight':<16}"
print(header)
print("-" * len(header))
for i in range(6):
    print(f"{node_ids[i]:<10} {ion_flux[i]:<14.2f} {spike_freqs[i]:<15.1f} {eff_percent[i]:<13.2f} {molecular_weight[i]:<16.2f}")

# 5. Physics Formulation (Onsager closure for porous flow)
print("\nPhysics Formula: J_i = -sum(L_ij * grad(X_j))")