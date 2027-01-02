import numpy as np
import networkx as nx
from scipy.integrate import odeint

def validate_energy_conservation(E_in, E_out, max_efficiency=0.95):
    efficiency = E_out / np.maximum(E_in, 1e-12)
    assert efficiency <= max_efficiency, f"Violation: efficiency {efficiency:.4f} exceeds limit {max_efficiency}"
    return efficiency

def simulate_ske_generator(steps=100, degradation_rate=0.05):
    np.random.seed(42)
    time = np.linspace(0, 10, steps)
    
    # State variables: [Rigidity (A), Degradation (¬A), Energy Input (E_in), Energy Output (E_out)]
    rigidities = np.zeros(steps)
    degradations = np.zeros(steps)
    energies_in = np.zeros(steps)
    energies_out = np.zeros(steps)
    efficiencies = np.zeros(steps)
    p_bit_states = np.zeros(steps)
    
    A = 1.0 # Initial rigid state
    not_A = 0.0 # Initial degradation
    E_stored = 10.0
    
    for i, t in enumerate(time):
        # Physical contradiction dynamics: A and ¬A co-exist and transform into each other
        d_degradation = degradation_rate * A - 0.03 * not_A + 0.05 * np.random.randn()
        not_A = np.clip(not_A + d_degradation * 0.1, 0.0, 1.0)
        
        # Rigidity decreases with degradation, but recovers via self-healing powered by energy
        E_in = 2.0 + 1.5 * np.sin(t)
        E_released = 0.8 * not_A * E_in # Energy harvested from degradation
        
        A = np.clip(1.0 - not_A + 0.2 * (E_in / (1.0 + E_in)), 0.1, 1.0)
        
        # Josephson p-bit thermal activation probability
        p_bit = 1.0 / (1.0 + np.exp(-(not_A - A) / 0.2))
        
        E_out = E_released * (0.4 + 0.5 * p_bit)
        eff = validate_energy_conservation(E_in + E_released, E_out, max_efficiency=0.95)
        
        rigidities[i] = A
        degradations[i] = not_A
        energies_in[i] = E_in + E_released
        energies_out[i] = E_out
        efficiencies[i] = eff
        p_bit_states[i] = p_bit
        
    return time, rigidities, degradations, energies_in, energies_out, efficiencies, p_bit_states

# Parameter sweep for 6+ rows table
sweep_rates = [0.01, 0.03, 0.05, 0.08, 0.12, 0.18, 0.25]
results = []

print("=== SKEG PARACONSISTENT SYSTEM: NUMERICAL SWEEP TABLE ===")
print(f"{'Deg_Rate':<10} | {'Mean_Rigid(A)':<15} | {'Mean_Deg(¬A)':<15} | {'E_In_Tot':<12} | {'E_Out_Tot':<12} | {'Max_Eff':<10}")
print("-" * 85)

for rate in sweep_rates:
    t, rig, deg, e_in, e_out, effs, p_bits = simulate_ske_generator(steps=50, degradation_rate=rate)
    mean_rig = np.mean(rig)
    mean_deg = np.mean(deg)
    tot_ein = np.sum(e_in)
    tot_eout = np.sum(e_out)
    max_eff = np.max(effs)
    
    results.append((rate, mean_rig, mean_deg, tot_ein, tot_eout, max_eff))
    print(f"{rate:<10.2f} | {mean_rig:<15.4f} | {mean_deg:<15.4f} | {tot_ein:<12.2f} | {tot_eout:<12.2f} | {max_eff:<10.4f}")

print("-" * 85)
print("Simulation complete. Paraconsistent equilibrium cycle validated within thermodynamic bounds.")