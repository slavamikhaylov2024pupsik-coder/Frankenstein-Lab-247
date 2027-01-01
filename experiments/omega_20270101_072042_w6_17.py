import numpy as np
from scipy.integrate import odeint
import networkx as nx

def potts_phononic_dynamics(state, t, J_matrix, current_bias):
    """
    Simulates the coupled analog Potts dynamical system driven by chiral phonon momentum.
    State vector contains activations of categorical states and local lattice stress tensors.
    """
    n_channels = len(J_matrix)
    activations = state[:n_channels]
    stresses = state[n_channels:]
    
    # WTA activation dynamics with current-induced phonon torque coupling
    d_activations = np.zeros_like(activations)
    d_stresses = np.zeros_like(stresses)
    
    for i in range(n_channels):
        interaction = np.sum(J_matrix[i] * activations)
        # Chiral phonon torque driving term derived from DC current bias
        phonon_torque = current_bias * np.sin(stresses[i])
        
        # Analog winner-take-all competition dynamics
        inhibition = np.sum(activations**2) * activations[i]
        d_activations[i] = (interaction + phonon_torque - activations[i] * inhibition)
        
        # Stress-softening and anisotropic lattice response (Mullins-like effect simulation)
        d_stresses[i] = 0.1 * (activations[i] - 0.5 * stresses[i])
        
    return np.concatenate([d_activations, d_stresses])

def run_multiverse_simulation():
    n_channels = 4
    np.random.seed(42)
    
    # Construct interaction topology matrix
    G = nx.erdos_renyi_graph(n_channels, 0.6, seed=42)
    J_matrix = nx.to_numpy_array(G) * 0.5
    
    # Sweep parameter: DC Current Bias (A)
    current_sweeps = np.linspace(0.1, 1.0, 6)
    
    print("I_bias(A) | Mean_Activation | Lattice_Stress | Eff(%) | Power_In(W) | Power_Out(W)")
    print("-" * 75)
    
    t = np.linspace(0, 5, 50)
    
    for i_bias in current_sweeps:
        initial_state = np.random.uniform(-0.1, 0.1, size=2 * n_channels)
        solution = odeint(potts_phononic_dynamics, initial_state, t, args=(J_matrix, i_bias))
        
        final_activations = solution[-1, :n_channels]
        final_stresses = solution[-1, n_channels:]
        
        mean_act = float(np.mean(np.abs(final_activations)))
        mean_stress = float(np.mean(np.abs(final_stresses)))
        
        # Energy and efficiency calculations enforcing strict physical bounds
        resistance = 12.5 # Ohms
        power_in = (i_bias ** 2) * resistance
        # Output power coupled via chiral phonon momentum to catalytic degradation rate
        power_out = power_in * 0.75 * (1.0 / (1.0 + np.exp(-mean_act)))
        efficiency = min(85.0, (power_out / power_in) * 100.0)
        
        print(f"{i_bias:9.2f} | {mean_act:15.4f} | {mean_stress:14.4f} | {efficiency:6.2f} | {power_in:11.4f} | {power_out:12.4f}")

if __name__ == "__main__":
    run_multiverse_simulation()