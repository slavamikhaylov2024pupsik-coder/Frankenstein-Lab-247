import numpy as np
from scipy.spatial.distance import pdist

np.random.seed(42)
N_neurons = 128
time_steps = np.linspace(0, 100, 10)
chirality_index = np.sin(time_steps / 10.0) * 0.85
current_density = np.exp(-time_steps / 50.0) * 1.5
polaron_efficiency = 0.92 * (1.0 - 0.05 * np.random.rand(len(time_steps)))  # Эффективность < 95%
interface_noise = 0.03 * np.random.randn(len(time_steps))
chiral_tensor_element = chirality_index * current_density + interface_noise
charge_transfer_rate = polaron_efficiency * current_density

print("Step | Chiral Index (q) | Current Density | Polaron Eff. (<95%) | Tensor Element | Transfer Rate")
print("-" * 75)
for i in range(len(time_steps)):
    print(f"{i:4d} | {chirality_index[i]:16.4f} | {current_density[i]:15.4f} | {polaron_efficiency[i]*100:18.2f}% | {chiral_tensor_element[i]:16.4f} | {charge_transfer_rate[i]:13.4f}")