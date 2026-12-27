import numpy as np
from scipy.integrate import odeint

def simulate_abi_system():
    t = np.linspace(0, 100, 1000)
    
    def model(y, t):
        V, C = y
        dVdt = -V + C + np.sin(t / 10.0)
        dCdt = -0.5 * C + 0.1 * V
        return [dVdt, dCdt]
    
    y0 = [0.0, 0.0]
    sol = odeint(model, y0, t)
    
    print(f"{'Time':<10} | {'Voltage':<10} | {'Chemical':<10}")
    print("-" * 35)
    for i in range(0, len(t), len(t)//5):
        print(f"{t[i]:<10.2f} | {sol[i, 0]:<10.4f} | {sol[i, 1]:<10.4f}")

if __name__ == "__main__":
    simulate_abi_system()