import numpy as np
import scipy.stats as stats
import networkx as nx

np.random.seed(42)

n_voxels = 10
elastic_modulus = np.random.uniform(1.0, 5.0, n_voxels)
poisson_ratio = np.random.uniform(0.2, 0.4, n_voxels)

G = nx.erdos_renyi_graph(n_voxels, 0.3)
connectivity = [len(list(G.neighbors(i))) for i in range(n_voxels)]

print(f"{'Voxel ID':<10} | {'Modulus (GPa)':<15} | {'Poisson Ratio':<15} | {'Neighbors':<10}")
print("-" * 60)
for i in range(n_voxels):
    print(f"{i:<10} | {elastic_modulus[i]:<15.3f} | {poisson_ratio[i]:<15.3f} | {connectivity[i]:<10}")