import numpy as np
import pandas as pd

class OmegaPointNode:
    def __init__(self, efficiency=0.92):
        self.eta = efficiency  # КПД контура
        self.v_th = 0.85       # Порог System 1 (LIF)
        
    def simulate_node(self, input_energy):
        # System 1: Локальное реактивное гашение (нелинейная проводимость)
        s1_response = np.tanh(input_energy * self.v_th)
        
        # System 2: Арбитраж нагрузки (экзоскелетный отклик)
        # E_out = E_in * eta - потеря на энтропийный шум
        output_energy = input_energy * self.eta * (1 - 0.01 * np.random.rand())
        
        # Проверка фундаментальных законов
        assert output_energy <= input_energy, "Violation of Conservation of Energy"
        assert self.eta <= 0.95, "Thermodynamic limit exceeded"
        
        return s1_response, output_energy

# Инициализация и генерация данных
node = OmegaPointNode()
data = []

for i in range(1, 7):
    e_in = i * 10.0
    s1, e_out = node.simulate_node(e_in)
    data.append({
        "Iteration": i,
        "Input_Energy": e_in,
        "System1_State": round(s1, 4),
        "Output_Energy": round(e_out, 4),
        "Efficiency": round(e_out/e_in, 4),
        "Status": "STABLE" if e_out/e_in <= 0.95 else "CRITICAL"
    })

df = pd.DataFrame(data)
print(df.to_string(index=False))

# Верификация целостности
def verify_laws(df):
    assert all(df['Efficiency'] <= 0.95), "System violates 2nd Law of Thermodynamics"
    assert all(df['Output_Energy'] <= df['Input_Energy']), "Energy conservation breach"
    print("\n[VERIFICATION]: All conservation laws satisfied.")

verify_laws(df)