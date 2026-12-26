import numpy as np
from scipy.integrate import odeint
import pandas as pd

def system_dynamics(y, t, alpha, beta, gamma, delta):
    x, z = y
    dxdt = alpha - beta * x
    dzdt = gamma * x - delta * z
    return [dxdt, dzdt]

t = np.linspace(0, 20, 10)
y0 = [1.0, 0.5]
params = (0.5, 0.1, 0.2, 0.1)
sol = odeint(system_dynamics, y0, t, args=params)

df = pd.DataFrame({
    'Time': t,
    'Substrate': sol[:, 0],
    'Product': sol[:, 1],
    'Rate_Change': np.gradient(sol[:, 1])
})

print(df.to_string(index=False))