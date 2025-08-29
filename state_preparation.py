from qiskit import QuantumCircuit
from qiskit.circuit.library import TwoLocal
import numpy as np

def get_tfim_hamiltonian(n_qubits, h=1.0):
    # Transverse Field Ising Model Hamiltonian (Pauli string form)
    from qiskit.quantum_info import SparsePauliOp
    pauli_labels = []
    coeffs = []
    # ZZ interactions
    for i in range(n_qubits - 1):
        label = ['I'] * n_qubits
        label[i] = 'Z'
        label[i+1] = 'Z'
        pauli_labels.append(''.join(label))
        coeffs.append(-1.0)
    # X field
    for i in range(n_qubits):
        label = ['I'] * n_qubits
        label[i] = 'X'
        pauli_labels.append(''.join(label))
        coeffs.append(h)
    return SparsePauliOp(pauli_labels, coeffs)

def prepare_state(H=None, n_qubits=4):
    # If no Hamiltonian provided, use TFIM
    if H is None:
        H = get_tfim_hamiltonian(n_qubits)
    ansatz = TwoLocal(n_qubits, ['ry', 'rz'], 'cx', reps=2, entanglement='linear')
    initial_point = np.random.uniform(0, 2*np.pi, ansatz.num_parameters)
    from qiskit_aer import Aer
    from qiskit import transpile
    def cost(params):
        qc = ansatz.assign_parameters(params, inplace=False)
        backend = Aer.get_backend('statevector_simulator')
        tqc = transpile(qc, backend)
        result = backend.run(tqc).result()
        state = result.get_statevector()
        state_np = state.data if hasattr(state, 'data') else np.array(state)
        # Compute <psi|H|psi>
        return np.real(np.dot(state_np.conj().T, H.to_matrix() @ state_np))
    from scipy.optimize import minimize
    result = minimize(cost, initial_point, method='COBYLA', options={'maxiter': 100})
    optimal_params = result.x
    ground_state = ansatz.assign_parameters(optimal_params, inplace=False)
    return ground_state
