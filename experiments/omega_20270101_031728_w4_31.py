import numpy as np
import scipy.integrate as integrate
import networkx as nx

def degradation_metamaterial_cycle(t_max=10.0, steps=1000):
    t = np.linspace(0, t_max, steps)
    dt = t[1] - t[0]
    
    # State variables: [Polymer Mass M, Magnetic Energy E_mag, Material Stiffness K, Neural Drive N]
    M = np.zeros(steps)
    E_mag = np.zeros(steps)
    K = np.zeros(steps)
    N = np.zeros(steps)
    
    # Initial conditions
    M[0] = 1.0  # Normalized polymer mass
    E_mag[0] = 0.1
    K[0] = 10.0 # Initial rigid state (A)
    N[0] = 0.0
    
    k_degrad = 0.15
    alpha = 0.8
    beta = 0.5
    efficiency = 0.75 # < 95%
    
    for i in range(1, steps):
        # Polymer degradation supplies energy (non-A: fluid/decay)
        dM = -k_degrad * M[i-1] * (1.0 + 0.2 * np.sin(t[i-1]))
        M[i] = np.clip(M[i-1] + dM * dt, 0.01, 1.0)
        
        # Energy conversion from degradation to magnetism
        input_energy = -dM * dt * 10.0
        dE = efficiency * input_energy - beta * E_mag[i-1]
        E_mag[i] = np.clip(E_mag[i-1] + dE, 0.0, 10.0)
        
        # Stiffness oscillates between fluid (low K) and rigid (high K) based on E_mag
        # Contradiction resolution: rigidity is maintained by continuous degradation flow
        K_target = 5.0 + 5.0 * np.tanh(E_mag[i] - 1.0)
        K[i] = K[i-1] + alpha * (K_target - K[i-1]) * dt
        
        # Neural feedback control (D3 concept)
        N[i] = np.clip(N[i-1] + (E_mag[i] - N[i-1]) * dt, 0.0, 1.0)
        
    return t, M, E_mag, K, N

t, M, E_mag, K, N = degradation_metamaterial_cycle()

print("Time(s) | Polymer(M) | MagEnergy(E) | Stiffness(K) | NeuralDrive(N)")
print("-" * 65)
indices = np.linspace(0, len(t)-1, 7, dtype=int)
for idx in indices:
    print(f"{t[idx]:6.2f}  | {M[idx]:10.4f} | {E_mag[idx]:12.4f} | {K[idx]:12.4f} | {N[idx]:14.4f}")

# Energy conservation check (fixed using scipy.integrate.trapezoid instead of deprecated np.trapz)
total_input_degradation = integrate.trapezoid(-np.gradient(M, t), t)
total_magnetic_work = integrate.trapezoid(E_mag, t)
assert total_magnetic_work <= total_input_degradation * 1.0, "Energy conservation violated!"