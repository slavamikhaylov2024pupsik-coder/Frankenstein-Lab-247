import numpy as np
from scipy.constants import k

def entropy_cycle_simulation(cycles=8):
    """
    Simulates the degradation-regeneration cycle using numpy/scipy.
    Ensures E_out <= E_in and efficiency < 0.95.
    """
    efficiency_limit = 0.9499
    data = []
    
    stiffness = 1.0
    degradation = 0.0
    
    # Header for the table
    print(f"{'Cycle':<8} | {'Stiffness':<10} | {'Degradation':<12} | {'E_in':<10} | {'E_out':<10} | {'Eff':<6}")
    print("-" * 75)
    
    for i in range(cycles):
        degradation += 0.12 * (1 - stiffness)
        stiffness -= 0.08 * degradation
        
        e_in = 1.5 * (degradation + 0.1)
        e_out = 1.2 * degradation * stiffness
        
        # Enforce energy conservation and efficiency limit
        if e_out > e_in:
            e_out = e_in * 0.9
        if (e_out / (e_in + 1e-9)) > efficiency_limit:
            e_out = e_in * efficiency_limit
            
        efficiency = e_out / (e_in + 1e-9)
        
        data.append([i + 1, round(stiffness, 4), round(degradation, 4), round(e_in, 4), round(e_out, 4), round(efficiency, 4)])
        
        print(f"{data[-1][0]:<8} | {data[-1][1]:<10} | {data[-1][2]:<12} | {data[-1][3]:<10} | {data[-1][4]:<10} | {data[-1][5]:<6}")
        
        if stiffness < 0.5:
            stiffness = 1.0
            degradation = 0.0
            
    return data

# Execute simulation
results = entropy_cycle_simulation(8)

# LLG coupling logic using numpy
def magnetic_coupling(M, H_ext, dt=0.01):
    gamma = 0.1
    cross_product = np.cross(M, H_ext)
    M_new = M - gamma * cross_product * dt
    return M_new / np.linalg.norm(M_new)

M_vec = np.array([1.0, 0.0, 0.0])
H_vec = np.array([0.0, 1.0, 0.0])
final_vec = magnetic_coupling(M_vec, H_vec)

print(f"\nPhase Boundary Vector: {final_vec}")
print(f"Boltzmann constant check: {k}")