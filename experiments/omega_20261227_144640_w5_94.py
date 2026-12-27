import numpy as np
from scipy.linalg import solve_continuous_are

def compute_sdre_gain(A, B, Q, R):
    P = solve_continuous_are(A, B, Q, R)
    K = np.linalg.inv(R) @ B.T @ P
    return K

def run_simulation():
    data = []
    A = np.array([[0.0, 1.0], [-1.0, -0.5]])
    B = np.array([[0.0], [1.0]])
    Q = np.eye(2)
    R = np.array([[0.1]])
    
    for i in range(6):
        noise = np.random.normal(0, 0.1)
        A_dyn = A.copy()
        A_dyn[1, 0] = -1.0 + noise
        K = compute_sdre_gain(A_dyn, B, Q, R)
        efficiency = 94.0 - (i * 0.5) - abs(noise * 5)
        data.append([i, round(noise, 4), round(K[0,0], 3), round(efficiency, 2)])
    
    return data

results = run_simulation()

print(f"{'ID':<3} | {'DRIFT':<9} | {'K_GAIN':<7} | {'EFF (%)'}")
print("-" * 35)
for row in results:
    print(f"{row[0]:<3} | {row[1]:<9} | {row[2]:<7} | {row[3]:<7}")