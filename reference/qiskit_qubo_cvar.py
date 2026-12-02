import json
import numpy as np
import pandas as pd
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import ParameterVector
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.quantum_info import SparsePauliOp
from qiskit_aer import AerSimulator


class HabitatProtectionQUBO:
    """
    Constrói a matriz QUBO, o Hamiltoniano de Ising e a função custo CVaR
    para o Challenge 4 (Choosing Where to Protect Amazon Habitats).
    """

    def __init__(
        self,
        cells_df: pd.DataFrame,
        meta: dict,
        alpha: float = 1.0,
        beta: float = 0.2,
        gamma: float = 0.15,
        lambda_budget: float = 3.0,
        n_slack_bits: int = 5,
        budget_target_frac: float = 0.95,
    ):
        """
        Parâmetros:
            cells_df: DataFrame lido de cells.csv
            meta: Dicionário lido de meta.json
            alpha: Peso da penalidade quadrática de aproximação às metas
            beta: Peso da recompensa linear de cobertura (evita penalizar excesso)
            gamma: Peso da conectividade espacial (arestas livres e vizinhos protegidos)
            lambda_budget: Peso da restrição orçamentária
            n_slack_bits: Número de qubits auxiliares para codificar a folga do orçamento
                          (0 para desativar qubits extras e usar penalidade centrada em tau)
            budget_target_frac: Fração alvo do orçamento (tau) usada se n_slack_bits == 0
        """
        self.meta = meta
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.lambda_budget = lambda_budget
        self.n_slack_bits = n_slack_bits
        self.budget_target_frac = budget_target_frac

        # Separar células por status
        self.free_df = cells_df[cells_df["status"] == "free"].reset_index(drop=True)
        self.prot_ids = set(cells_df[cells_df["status"] == "protected"]["cell_id"])
        self.n_free = len(self.free_df)
        self.n_qubits = self.n_free + self.n_slack_bits

        # Mapear cell_id -> índice [0 .. n_free - 1]
        self.id_to_idx = {
            cid: idx for idx, cid in enumerate(self.free_df["cell_id"])
        }

        self.budget = float(meta["budget"])
        self._prepare_normalized_data()

    def _prepare_normalized_data(self):
        """Normaliza áreas pelos déficits remanescentes e custos pelo orçamento."""
        # Custos normalizados c_tilde_i = c_i / B
        self.c_raw = self.free_df["cost"].to_numpy(dtype=float)
        self.c_tilde = self.c_raw / self.budget

        # Habitats com meta ativa em meta.json
        targets_dict = self.meta["targets"]
        self.habitats = []
        a_tilde_list = []

        for h, info in targets_dict.items():
            target_ha = float(info["target_ha"])
            already_ha = float(info["already_protected_ha"])
            deficit = max(0.0, target_ha - already_ha)
            col_name = f"{h}_ha" if not h.endswith("_ha") else h

            if deficit > 0 and col_name in self.free_df.columns:
                self.habitats.append(h)
                areas = self.free_df[col_name].to_numpy(dtype=float)
                a_tilde_list.append(areas / deficit)

        # Matriz A_tilde de shape (n_habitats, n_free)
        self.A_tilde = np.array(a_tilde_list) if a_tilde_list else np.zeros((0, self.n_free))

        # Extrair adjacências livres-livres e contagem de vizinhos já protegidos
        self.free_edges = []
        self.d_prot = np.zeros(self.n_free, dtype=float)

        for idx, row in self.free_df.iterrows():
            neighbors_str = str(row["neighbors"])
            if not neighbors_str or neighbors_str == "nan":
                continue
            for nb_str in neighbors_str.split(";"):
                nb_id = int(nb_str.strip())
                if nb_id in self.prot_ids:
                    self.d_prot[idx] += 1.0
                elif nb_id in self.id_to_idx:
                    j = self.id_to_idx[nb_id]
                    if idx < j:
                        self.free_edges.append((idx, j))

    def build_qubo(self) -> tuple[np.ndarray, float]:
        """
        Constrói a matriz QUBO simétrica Q (n_qubits x n_qubits) e a constante C_qubo
        tais que E(q) = q^T Q q + C_qubo.
        """
        Q = np.zeros((self.n_qubits, self.n_qubits), dtype=float)
        const = 0.0

        # 1. Cobertura de habitats: alpha * sum_h (sum_i a_tilde_{h,i} x_i - 1)^2 - beta * sum_{h,i} a_tilde_{h,i} x_i
        for h_idx in range(self.A_tilde.shape[0]):
            a = self.A_tilde[h_idx]
            # (sum a_i x_i - 1)^2 = sum_i (a_i^2 - 2 a_i) x_i + 2 sum_{i<j} a_i a_j x_i x_j + 1
            Q[:self.n_free, :self.n_free] += self.alpha * np.outer(a, a)
            np.fill_diagonal(
                Q[:self.n_free, :self.n_free],
                np.diag(Q[:self.n_free, :self.n_free]) - 2.0 * self.alpha * a - self.beta * a,
            )
            const += self.alpha

        # 2. Conectividade espacial: -gamma * (sum_{(i,j)} x_i x_j + sum_i d_prot_i x_i)
        for i, j in self.free_edges:
            Q[i, j] -= 0.5 * self.gamma
            Q[j, i] -= 0.5 * self.gamma

        for i in range(self.n_free):
            Q[i, i] -= self.gamma * self.d_prot[i]

        # 3. Restrição orçamentária
        if self.n_slack_bits > 0:
            # Codificação exata: (sum_i c_tilde_i x_i + sum_k w_k s_k - 1)^2
            denom = (2 ** self.n_slack_bits) - 1
            s_weights = np.array([(2 ** k) / denom for k in range(self.n_slack_bits)])
            full_w = np.concatenate([self.c_tilde, s_weights])

            Q += self.lambda_budget * np.outer(full_w, full_w)
            np.fill_diagonal(Q, np.diag(Q) - 2.0 * self.lambda_budget * full_w)
            const += self.lambda_budget
        else:
            # Sem qubits auxiliares: lambda_B * (sum_i c_tilde_i x_i - tau)^2
            tau = self.budget_target_frac
            Q[:self.n_free, :self.n_free] += self.lambda_budget * np.outer(self.c_tilde, self.c_tilde)
            np.fill_diagonal(
                Q[:self.n_free, :self.n_free],
                np.diag(Q[:self.n_free, :self.n_free]) - 2.0 * self.lambda_budget * tau * self.c_tilde,
            )
            const += self.lambda_budget * (tau ** 2)

        # Garantir simetria numérica
        Q = 0.5 * (Q + Q.T)
        return Q, const

    def to_ising_hamiltonian(self) -> tuple[SparsePauliOp, float]:
        """
        Converte a matriz QUBO no Hamiltoniano de Ising H_C = sum h_m Z_m + sum J_{mn} Z_m Z_n + offset.
        Mapeamento: q_m = (1 - Z_m) / 2.
        """
        Q, c_qubo = self.build_qubo()
        n = self.n_qubits

        h = np.zeros(n, dtype=float)
        J = np.zeros((n, n), dtype=float)
        offset = c_qubo

        for m in range(n):
            offset += 0.5 * Q[m, m]
            h[m] -= 0.5 * Q[m, m]
            for k in range(m + 1, n):
                # Como Q é simétrica, Q[m, k] + Q[k, m] = 2 * Q[m, k]
                q_mk = Q[m, k] + Q[k, m]
                offset += 0.25 * q_mk
                h[m] -= 0.25 * q_mk
                h[k] -= 0.25 * q_mk
                J[m, k] += 0.25 * q_mk

        # termo ("Z", [m], h_m) atua no qubit m; ("ZZ", [m, k], J_mk) nos qubits m e k
        terms = [("Z", [m], float(h[m])) for m in range(n) if abs(h[m]) > 1e-12]
        terms += [("ZZ", [m, k], float(J[m, k])) for m in range(n) for k in range(m + 1, n)
                  if abs(J[m, k]) > 1e-12]

        H_cost = SparsePauliOp.from_sparse_list(terms, num_qubits=n)
        return H_cost, offset

    def evaluate_classical_energy(self, bitstrings: np.ndarray, hard_penalty: float = 50.0) -> np.ndarray:
        """
        Avalia a energia clássica exata de um lote de bitstrings (shape: [n_shots, n_qubits]),
        aplicando penalidade rígida caso o orçamento seja ultrapassado (para uso no CVaR).
        """
        Q, c_qubo = self.build_qubo()
        # Energia QUBO vetorizada: diag(B @ Q @ B^T) + c_qubo
        energies = np.einsum("bi,ij,bj->b", bitstrings, Q, bitstrings) + c_qubo

        # Verificar violação real de orçamento apenas nas n_free variáveis de decisão
        x_bits = bitstrings[:, :self.n_free]
        spent_ratio = x_bits @ self.c_tilde
        excess = np.maximum(0.0, spent_ratio - 1.0)
        energies += hard_penalty * (excess ** 2)

        return energies


# ==============================================================================
# Exemplo de uso: Circuito Variacional (QAOA) + Função Custo CVaR em Qiskit
# ==============================================================================
def make_qaoa_sampler(H_cost: SparsePauliOp, n_qubits: int, n_layers: int, shots: int,
                      seed: int | None = None):
    """QAOA em Qiskit: |+>^n, depois por camada exp(-i gamma H_C) e exp(-i beta sum X).
    Retorna f(params) -> amostras [shots, n_qubits], coluna i = qubit i."""
    gammas = ParameterVector("gamma", n_layers)
    betas = ParameterVector("beta", n_layers)
    H_mixer = SparsePauliOp.from_sparse_list([("X", [i], 1.0) for i in range(n_qubits)],
                                             num_qubits=n_qubits)
    qc = QuantumCircuit(n_qubits)
    qc.h(range(n_qubits))
    for layer in range(n_layers):
        qc.append(PauliEvolutionGate(H_cost, time=gammas[layer]), range(n_qubits))
        qc.append(PauliEvolutionGate(H_mixer, time=betas[layer]), range(n_qubits))
    qc.measure_all()
    sim = AerSimulator(seed_simulator=seed)
    tqc = transpile(qc, sim)

    def qaoa_circuit(params):
        bound = tqc.assign_parameters({gammas: list(params[:n_layers]),
                                       betas: list(params[n_layers:])})
        memory = sim.run(bound, shots=shots, memory=True).result().get_memory()
        # Qiskit escreve o qubit 0 à direita: inverter para coluna i = qubit i
        return np.array([[int(b) for b in reversed(m)] for m in memory], dtype=float)

    return qaoa_circuit


def build_cvar_qaoa_cost(problem: HabitatProtectionQUBO, n_layers: int = 2, eta: float = 0.2, shots: int = 1000):
    """
    Retorna a função custo CVaR-eta pronta para ser minimizada por um otimizador clássico
    (ex: scipy.optimize.minimize(..., method='COBYLA')).
    """
    H_cost, _ = problem.to_ising_hamiltonian()
    qaoa_circuit = make_qaoa_sampler(H_cost, problem.n_qubits, n_layers, shots)

    def cvar_cost_fn(params: np.ndarray) -> float:
        samples = np.asarray(qaoa_circuit(params), dtype=float)
        energies = problem.evaluate_classical_energy(samples)

        # Seleciona a fração eta de amostras de menor energia (cauda inferior)
        k_top = max(1, int(np.ceil(eta * len(energies))))
        lowest_energies = np.partition(energies, k_top - 1)[:k_top]
        return float(np.mean(lowest_energies))

    return cvar_cost_fn, qaoa_circuit


if __name__ == "__main__":
    # --- Teste rápido com dados sintéticos no formato do Challenge 4 ---
    sample_cells = pd.DataFrame({
        "cell_id": [1, 2, 3, 4],
        "status": ["free", "free", "free", "protected"],
        "cost": [1200.0, 2500.0, 1800.0, 0.0],
        "forest_ha": [2000.0, 500.0, 1500.0, 3000.0],
        "wetland_ha": [100.0, 1200.0, 400.0, 200.0],
        "neighbors": ["2;4", "1;3", "2", "1"],
    })
    sample_meta = {
        "budget": 3100.0,
        "targets": {
            "forest": {"target_ha": 6000.0, "already_protected_ha": 3000.0},
            "wetland": {"target_ha": 1500.0, "already_protected_ha": 200.0},
        },
    }

    qubo_model = HabitatProtectionQUBO(sample_cells, sample_meta, n_slack_bits=3)
    H_C, offset = qubo_model.to_ising_hamiltonian()
    print(f"Total de qubits: {qubo_model.n_qubits} ({qubo_model.n_free} livres + {qubo_model.n_slack_bits} slack)")
    print(f"Termos de Pauli no Hamiltoniano: {len(H_C)}")

    cost_fn, _ = build_cvar_qaoa_cost(qubo_model, n_layers=2, eta=0.2, shots=500)
    init_params = np.random.uniform(0, np.pi, size=4)
    print(f"Custo CVaR inicial: {cost_fn(init_params):.4f}")