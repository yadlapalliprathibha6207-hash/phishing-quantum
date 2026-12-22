from math import pi

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector


feature_values = [pi / 4, pi / 3]

circuit = QuantumCircuit(2)
circuit.ry(feature_values[0], 0)
circuit.ry(feature_values[1], 1)
circuit.cx(0, 1)

state = Statevector.from_instruction(circuit)

print("Circuit:")
print(circuit.draw(output="text"))
print("\nSimulated probabilities:")
print(state.probabilities_dict())