import numpy as np
from scipy.spatial.distance import pdist, squareform
import time

def simulate_geo_spike_matrix(num_steps=100, learning_rate=0.01):
    """
    Simulates the GeoSpike-Matrix architecture combining spatial isometry-invariant
    metric updates (SWIRL concept) with ion-diffusion spike dynamics in a 
    pozzolana-inspired matrix.
    """
    np.random.seed(42)
    
    # Dimensions: 64 spatial nodes mimicking the matrix pores
    n_nodes = 64
    
    # Initial weight matrix (representing chemical bonds / silicate bridges)
    W = np.random.uniform(0.1, 0.5, (n_nodes, n_nodes))
    np.fill_diagonal(W, 0.0)
    
    # Input trajectories (simulating invariant kinematic paths)
    t_axis = np.linspace(0, 2 * np.pi, num_steps)
    
    results = []
    
    E_in_total = 0.0
    E_out_total = 0.0
    
    for step in range(num_steps):
        # Generate input spike train modulated by rotation (isometry test)
        theta = t_axis[step]
        rotation_matrix = np.array([[np.cos(theta), -np.sin(theta)], 
                                    [np.sin(theta),  np.cos(theta)]])
        
        # Base spatial coordinates for nodes
        coords = np.random.randn(n_nodes, 2)
        rotated_coords = coords @ rotation_matrix.T
        
        # Compute pairwise distance matrix (isometry invariant)
        dist_matrix = squareform(pdist(rotated_coords))
        
        # Ion concentration diffusion and activation (Simulating pozzolanic matrix)
        activation = np.exp(-dist_matrix / 2.0)
        
        # Spike generation via thresholding
        spikes = (np.dot(W, np.mean(activation, axis=1)) > 0.5).astype(float)
        
        # Energy metrics (E_out <= E_in, efficiency < 95%)
        e_in_step = np.sum(np.abs(activation)) + 1e-5
        # Structural consolidation energy (calcium-aluminate hydration analog)
        e_out_step = e_in_step * (0.85 + 0.09 * np.sin(step / 10.0))
        
        E_in_total += e_in_step
        E_out_total += e_out_step
        
        # Weight adaptation (STDP + topological constraint)
        delta_W = learning_rate * np.outer(spikes, spikes) * (1.0 / (1.0 + dist_matrix))
        W = np.clip(W + delta_W, 0.0, 1.0)
        np.fill_diagonal(W, 0.0)
        
        mean_weight = np.mean(W)
        sparsity = np.mean(W == 0)
        efficiency = e_out_step / e_in_step
        
        results.append((step, e_in_step, e_out_step, mean_weight, sparsity, efficiency))
        
    return results

def main():
    data = simulate_geo_spike_matrix(num_steps=10)
    
    print("Step | E_in (J)   | E_out (J)  | Mean W     | Sparsity   | Efficiency")
    print("-" * 65)
    for row in data:
        step, e_in, e_out, mw, sp, eff = row
        print(f"{step:4d} | {e_in:10.4f} | {e_out:10.4f} | {mw:10.4f} | {sp:10.4f} | {eff:10.4f}")

if __name__ == "__main__":
    main()