"""Solvers clássicos, QPU e híbrido / Classical, QPU and hybrid solvers / Solvers clásicos, QPU e híbrido.

PT: nenhuma função de QPU/híbrido é chamada pelo modo seco. Falhas de embedding
acontecem antes da submissão e, portanto, antes de consumir cota de amostragem.
EN: dry-run never calls QPU/hybrid functions. Embedding failures occur before
submission and therefore before sampling quota is consumed.
ES: el modo seco nunca llama a QPU/híbrido. Los fallos de embedding ocurren antes
del envío y, por tanto, antes de consumir cuota de muestreo.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Callable

from .data import normalize_text
from .formulation import QUBOModel, bits_from_sample, qubo_energy

SOLVER_ALIASES = {
    "sa": "sa", "classical": "sa", "classico": "sa", "classical_annealing": "sa",
    "simulated_annealing": "sa", "annealing_classico": "sa", "recocido_simulado": "sa",
    "tabu": "tabu", "tabu_search": "tabu", "busca_tabu": "tabu", "busqueda_tabu": "tabu",
    "local": "local", "local_search": "local", "steepest_descent": "local",
    "descida_local": "local", "descenso_local": "local", "busca_local": "local",
    "cpsat": "cpsat", "cp_sat": "cpsat", "cp-sat": "cpsat",
    "ortools": "cpsat", "or_tools": "cpsat", "programacao_inteira": "cpsat",
    "qa": "qpu", "qpu": "qpu", "quantum": "qpu", "quantum_annealing": "qpu",
    "quantico": "qpu", "cuantico": "qpu", "dwave": "qpu",
    "hybrid": "hybrid", "hibrido": "hybrid", "hibrida": "hybrid",
    "leap": "hybrid", "leap_hybrid": "hybrid", "leap_hybrid_bqm": "hybrid",
}


class SolverNoSolution(RuntimeError):
    """PT: ausência de solução é um resultado científico, não uma falha oculta.

    EN: no-solution is a scientific result, not a hidden solver failure.
    ES: sin solución es un resultado científico, no un fallo oculto.
    """

    def __init__(self, status: str, metadata: dict):
        self.status = status
        self.metadata = metadata
        super().__init__(f"CP-SAT sem solução / no solution / sin solución: status={status}")


def normalize_solver(solver: str) -> str:
    """PT: normaliza aliases; erros explícitos evitam silenciosamente não rodar nada.
    EN: normalize aliases; explicit errors avoid silently running nothing.
    ES: normaliza alias; errores explícitos evitan no ejecutar nada en silencio."""
    key = normalize_text(solver)
    if key not in SOLVER_ALIASES:
        raise ValueError(
            f"Solver desconhecido / Unknown solver / Solver desconocido: {solver!r}. "
            "Use sa, tabu, local, cpsat, qpu/qa ou/o hybrid/hibrido."
        )
    return SOLVER_ALIASES[key]


def estimate_qpu_ms(reads: int, batch_size: int, annealing_time_us: float = 20.0, margin: float = 1.25) -> float:
    """PT: estimativa conservadora, não medição nem garantia de cobrança.
    EN: conservative estimate, neither a measurement nor a billing guarantee.
    ES: estimación conservadora, no medición ni garantía de facturación."""
    if reads <= 0 or batch_size <= 0 or annealing_time_us <= 0 or margin < 1:
        raise ValueError("Estimativa exige valores positivos e margem>=1 / Estimate requires positive values and margin>=1 / La estimación exige valores positivos y margen>=1")
    batches = math.ceil(reads / batch_size)
    full, remainder = divmod(reads, batch_size)
    # 55 ms de overhead + 84 µs por leitura/atraso + tempo de recozimento.
    # 55 ms overhead + 84 µs per read/delay + annealing time.
    # 55 ms de overhead + 84 µs por lectura/espera + tiempo de recocido.
    total = sum(55.0 + n * (84.0 + annealing_time_us) / 1000.0 for n in [batch_size] * full + ([remainder] if remainder else []))
    return float(margin * total)


def _json_safe_info(info: dict | None) -> dict:
    """PT: preserva apenas informação serializável, sem segredos do cliente.
    EN: keep only serializable information, without client secrets.
    ES: conserva solo información serializable, sin secretos del cliente."""
    if not info:
        return {}
    try:
        json.dumps(info)
        return dict(info)
    except (TypeError, ValueError):
        return {str(k): str(v) for k, v in info.items()}


def _records_from_sampleset(model: QUBOModel, sampleset) -> list[dict]:
    """PT: converte SampleSet sem agregação; cada leitura permanece auditável.
    EN: convert an unaggregated SampleSet; every read remains auditable.
    ES: convierte SampleSet sin agregación; cada lectura queda auditable."""
    records = []
    for datum in sampleset.data(fields=["sample", "energy"], sorted_by=None):
        sample = dict(datum.sample)
        bits = bits_from_sample(sample, model.names)
        records.append({"sample": dict(zip(model.names, bits)), "energy": float(datum.energy)})
    return records


def _internal_sa(model: QUBOModel, reads: int, seed: int, sweeps: int) -> list[dict]:
    """PT: Metropolis com temperatura geométrica e atualização incremental de ΔE.
    EN: Metropolis with geometric cooling and incremental ΔE updates.
    ES: Metropolis con enfriamiento geométrico y actualización incremental de ΔE.

    Esta reserva torna o pacote testável sem Ocean; não reproduz o hardware.
    This fallback enables tests without Ocean; it does not emulate hardware.
    Esta alternativa permite pruebas sin Ocean; no emula el hardware.
    """
    rng = random.Random(seed)
    n = len(model.names)
    linear = [model.qubo.get((i, i), 0.0) for i in range(n)]
    neighbors: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    scale = max((abs(q) for q in model.qubo.values()), default=1.0)
    for (i, j), q in model.qubo.items():
        if i != j:
            neighbors[i].append((j, q))
            neighbors[j].append((i, q))
    t_initial = max(scale, 1e-12)
    t_final = max(t_initial * 1e-4, 1e-12)
    cooling = (t_final / t_initial) ** (1.0 / max(1, sweeps - 1))
    records = []
    for _ in range(reads):
        bits = [rng.randrange(2) for _ in range(n)]
        fields = linear[:]
        for i in range(n):
            fields[i] += sum(q * bits[j] for j, q in neighbors[i])
        energy = qubo_energy(model, bits)
        temperature = t_initial
        for _sweep in range(sweeps):
            for _flip in range(n):
                i = rng.randrange(n)
                delta = (1 - 2 * bits[i]) * fields[i]
                if delta <= 0 or rng.random() < math.exp(-min(delta / temperature, 700.0)):
                    old = bits[i]
                    bits[i] = 1 - old
                    energy += delta
                    for j, q in neighbors[i]:
                        fields[j] += q * (bits[i] - old)
            temperature *= cooling
        # Recalcular elimina deriva numérica acumulada / recompute removes drift /
        # Recalcular elimina la deriva numérica acumulada.
        records.append({"sample": dict(zip(model.names, bits)), "energy": qubo_energy(model, bits)})
    return records


def solve_sa(model: QUBOModel, reads: int = 1000, seed: int = 42, sweeps: int = 500, prefer_ocean: bool = True) -> tuple[list[dict], dict]:
    """PT: usa dwave-samplers se disponível; senão, SA local claramente rotulado.
    EN: use dwave-samplers when available; otherwise use clearly labelled local SA.
    ES: usa dwave-samplers si está disponible; si no, SA local claramente etiquetado."""
    if reads <= 0 or sweeps <= 0 or seed < 0:
        raise ValueError("reads/sweeps positivos e seed>=0 / positive reads/sweeps and seed>=0 / reads/sweeps positivos y seed>=0")
    start = time.perf_counter()
    backend = "internal_python_sa"
    if prefer_ocean:
        try:
            from dwave.samplers import SimulatedAnnealingSampler
            response = SimulatedAnnealingSampler().sample(
                model.to_bqm(), num_reads=reads, num_sweeps=sweeps, seed=seed, aggregate=False
            )
            records = _records_from_sampleset(model, response)
            backend = "dwave.samplers.SimulatedAnnealingSampler"
            info = _json_safe_info(response.info)
        except ImportError:
            records = _internal_sa(model, reads, seed, sweeps)
            info = {}
    else:
        records = _internal_sa(model, reads, seed, sweeps)
        info = {}
    return records, {"backend": backend, "wall_seconds": time.perf_counter() - start, "info": info, "sweeps": sweeps}


def _interaction_data(model: QUBOModel) -> tuple[list[float], list[list[tuple[int, float]]]]:
    """PT/EN/ES: campos lineares e vizinhos para atualizações incrementais."""
    n = len(model.names)
    linear = [model.qubo.get((i, i), 0.0) for i in range(n)]
    neighbors: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for (i, j), q in model.qubo.items():
        if i != j:
            neighbors[i].append((j, q))
            neighbors[j].append((i, q))
    return linear, neighbors


def _local_fields(bits: list[int], linear: list[float], neighbors: list[list[tuple[int, float]]]) -> list[float]:
    """PT/EN/ES: campo local de cada bit para calcular ΔE em O(1)."""
    return [
        linear[i] + sum(q * bits[j] for j, q in neighbors[i])
        for i in range(len(bits))
    ]


def _flip_bit(bits: list[int], fields: list[float], i: int, neighbors: list[list[tuple[int, float]]]) -> float:
    """PT/EN/ES: aplica um flip e devolve sua variação exata de energia QUBO."""
    delta = (1 - 2 * bits[i]) * fields[i]
    old = bits[i]
    bits[i] = 1 - old
    for j, q in neighbors[i]:
        fields[j] += q * (bits[i] - old)
    return delta


def _steepest_descent(
    model: QUBOModel,
    initial_bits: list[int],
    max_steps: int,
) -> tuple[list[int], int]:
    """PT: escolhe o flip mais negativo até um ótimo local de um flip.

    EN: choose the most improving flip until reaching a one-flip local optimum.
    ES: elige el flip más negativo hasta alcanzar un óptimo local de un flip.
    """
    bits = list(initial_bits)
    linear, neighbors = _interaction_data(model)
    fields = _local_fields(bits, linear, neighbors)
    steps = 0
    for _ in range(max_steps):
        deltas = [(1 - 2 * bits[i]) * fields[i] for i in range(len(bits))]
        i = min(range(len(bits)), key=lambda k: (deltas[k], k))
        if deltas[i] >= -1e-15:
            break
        _flip_bit(bits, fields, i, neighbors)
        steps += 1
    return bits, steps


def solve_local(model: QUBOModel, reads: int = 1000, seed: int = 42, sweeps: int = 500) -> tuple[list[dict], dict]:
    """PT: descida mais íngreme a partir de ``reads`` estados aleatórios.

    ``sweeps`` limita os flips aceitos por trajetória. O método é determinístico
    para uma semente, não exige Ocean e não acessa QPU/Leap. O reparo de folga,
    quando possível, é aplicado posteriormente por ``summarize_samples``.

    EN: steepest descent from random states; no Ocean, QPU or Leap required.
    ES: descenso más pronunciado desde estados aleatorios; sin Ocean, QPU ni Leap.
    """
    if reads <= 0 or sweeps <= 0 or seed < 0:
        raise ValueError("reads/sweeps positivos e seed>=0 / positive reads/sweeps and seed>=0 / reads/sweeps positivos y seed>=0")
    start = time.perf_counter()
    rng = random.Random(seed)
    records = []
    steps_taken = []
    for _ in range(reads):
        initial = [rng.randrange(2) for _ in model.names]
        bits, steps = _steepest_descent(model, initial, sweeps)
        steps_taken.append(steps)
        records.append({"sample": dict(zip(model.names, bits)), "energy": qubo_energy(model, bits)})
    return records, {
        "backend": "deterministic_steepest_descent", "wall_seconds": time.perf_counter() - start,
        "max_flips_per_read": sweeps, "mean_flips": sum(steps_taken) / len(steps_taken),
        "max_flips_observed": max(steps_taken), "info": {},
    }


def refine_samples(model: QUBOModel, samples: list[dict], max_steps: int = 500) -> tuple[list[dict], dict]:
    """PT: refina amostras existentes de SA/QPU/outro solver sem usar serviços.

    EN: refine existing SA/QPU/other samples locally without service calls.
    ES: refina muestras existentes de SA/QPU/otro solver sin llamar servicios.
    """
    if not samples or max_steps <= 0:
        raise ValueError("samples não vazio e max_steps positivo / non-empty samples and positive max_steps / samples no vacío y max_steps positivo")
    start = time.perf_counter()
    records = []
    improvements = []
    for record in samples:
        initial = bits_from_sample(record["sample"], model.names)
        bits, steps = _steepest_descent(model, initial, max_steps)
        energy = qubo_energy(model, bits)
        improvements.append(float(record.get("energy", record.get("energy_reported", energy))) - energy)
        records.append({"sample": dict(zip(model.names, bits)), "energy": energy})
    return records, {
        "backend": "steepest_descent_refinement", "wall_seconds": time.perf_counter() - start,
        "input_reads": len(samples), "mean_energy_improvement": sum(improvements) / len(improvements),
        "max_steps": max_steps, "info": {},
    }


def solve_tabu(
    model: QUBOModel,
    reads: int = 1000,
    seed: int = 42,
    sweeps: int = 500,
    tenure: int = 10,
) -> tuple[list[dict], dict]:
    """PT: busca tabu de um flip com aspiração pelo melhor valor da trajetória.

    Cada leitura é uma trajetória independente. O melhor estado visitado, não
    necessariamente o último, é devolvido. Movimentos tabu podem ser aceitos por
    aspiração quando melhoram o incumbente. Tudo é local e determinístico para
    a semente; nenhuma QPU ou serviço Leap é acessado.

    EN: one-flip tabu search with incumbent-based aspiration; return the best
    visited state of every independent trajectory. No QPU/Leap access.
    ES: búsqueda tabú de un flip con aspiración; devuelve el mejor estado de
    cada trayectoria independiente. No accede a QPU ni Leap.
    """
    if reads <= 0 or sweeps <= 0 or seed < 0 or tenure <= 0:
        raise ValueError("reads/sweeps/tenure positivos e seed>=0 / positive reads/sweeps/tenure and seed>=0 / reads/sweeps/tenure positivos y seed>=0")
    start = time.perf_counter()
    rng = random.Random(seed)
    linear, neighbors = _interaction_data(model)
    n = len(model.names)
    records = []
    accepted_steps = []
    for _ in range(reads):
        bits = [rng.randrange(2) for _ in range(n)]
        fields = _local_fields(bits, linear, neighbors)
        energy = qubo_energy(model, bits)
        best_bits = bits[:]
        best_energy = energy
        tabu_until = [0] * n
        steps = 0
        for step in range(sweeps):
            candidates = []
            for i in range(n):
                delta = (1 - 2 * bits[i]) * fields[i]
                aspirational = energy + delta < best_energy - 1e-15
                if step >= tabu_until[i] or aspirational:
                    candidates.append((delta, i))
            if not candidates:
                break
            best_delta = min(delta for delta, _ in candidates)
            tied = [i for delta, i in candidates if abs(delta - best_delta) <= 1e-15]
            i = tied[rng.randrange(len(tied))]
            energy += _flip_bit(bits, fields, i, neighbors)
            # PT: pequena variação de tenure reduz ciclos sem perder reprodutibilidade.
            # EN: slight tenure variation reduces cycles while retaining reproducibility.
            # ES: una pequeña variación reduce ciclos y mantiene reproducibilidad.
            tabu_until[i] = step + tenure + rng.randrange(3) + 1
            steps += 1
            if energy < best_energy - 1e-15:
                best_energy = energy
                best_bits = bits[:]
        accepted_steps.append(steps)
        # PT: recalcula a energia para eliminar deriva numérica acumulada.
        # EN/ES: recompute energy to remove accumulated numerical drift / deriva numérica.
        records.append({"sample": dict(zip(model.names, best_bits)), "energy": qubo_energy(model, best_bits)})
    return records, {
        "backend": "one_flip_tabu_search", "wall_seconds": time.perf_counter() - start,
        "iterations_per_read": sweeps, "tabu_tenure": tenure,
        "mean_accepted_steps": sum(accepted_steps) / len(accepted_steps), "info": {},
    }


def solve_cpsat(
    model: QUBOModel,
    time_limit: float = 60.0,
    seed: int = 42,
    workers: int = 5,
    objective_scale: int = 1_000_000_000_000,
    log_search: bool = False,
) -> tuple[list[dict], dict]:
    """PT: resolve o QUBO factível por programação inteira com CP-SAT.

    Cada produto ``x_i*x_j`` vira ``z_ij`` com as três desigualdades exatas de
    McCormick binário. A igualdade ``custo_int+folga=B_int`` impõe ``u_Delta=0``;
    logo a penalidade de orçamento vale zero e não entra novamente no objetivo.
    Constantes não alteram o minimizador e também ficam fora do objetivo CP-SAT.
    Os coeficientes reais são multiplicados por ``objective_scale`` e arredondados
    para inteiros, uma exigência do CP-SAT. A solução retornada tem sua energia
    recalculada com todos os coeficientes originais. ``OPTIMAL`` certifica o
    objetivo escalado; sob limite de tempo, ``FEASIBLE`` não prova otimalidade.

    EN: exact binary-product linearization and a hard quantized-budget equality.
    CP-SAT requires integer objective coefficients; final energies are recomputed
    at full precision. OPTIMAL certifies the scaled objective, FEASIBLE does not.
    ES: linealización binaria exacta y presupuesto cuantizado como igualdad dura.
    CP-SAT exige coeficientes enteros; la energía final se recalcula con precisión
    completa. OPTIMAL certifica el objetivo escalado; FEASIBLE no prueba optimalidad.
    """
    if getattr(model, "formulation_mode", "soft") == "hard_targets_cost_connectivity":
        return _solve_cpsat_hard_targets(
            model, time_limit=time_limit, seed=seed, workers=workers,
            objective_scale=objective_scale, log_search=log_search,
        )
    if not math.isfinite(time_limit) or time_limit <= 0:
        raise ValueError("time_limit positivo / positive time_limit / time_limit positivo")
    if isinstance(seed, bool) or seed < 0 or isinstance(workers, bool) or workers <= 0:
        raise ValueError("seed>=0 e workers>0 / seed>=0 and workers>0 / seed>=0 y workers>0")
    if isinstance(objective_scale, bool) or not isinstance(objective_scale, int) or objective_scale <= 0:
        raise ValueError("objective_scale inteiro positivo / positive integer / entero positivo")
    try:
        import ortools
        from ortools.sat.python import cp_model
    except ImportError as exc:
        raise RuntimeError(
            "CP-SAT requer OR-Tools / requires OR-Tools / requiere OR-Tools: "
            "python -m pip install -r requirements-cpsat.txt"
        ) from exc

    start = time.perf_counter()
    cp = cp_model.CpModel()
    variables = [cp.NewBoolVar(name) for name in model.names]
    integer_cost = sum(model.weights[i] * variables[i] for i in range(model.n))
    integer_slack = sum((2 ** k) * variables[model.n + k] for k in range(model.m))
    cp.Add(integer_cost + integer_slack == model.integer_budget)

    terms = []
    products = 0
    for (i, j), stored_coefficient in sorted(model.qubo.items()):
        if j >= model.n:
            # PT: todos os termos com folga pertencem à penalidade que é zero
            # sob a igualdade dura. EN/ES: no double-counting of budget penalty.
            continue
        # PT: os termos orçamentários entre variáveis x estão misturados aos
        # demais coeficientes do QUBO; é preciso subtraí-los, não apenas omitir y.
        # EN: subtract budget contributions shared with selection coefficients.
        # ES: resta las contribuciones presupuestarias mezcladas con x.
        if i == j:
            weight = model.weights[i]
            coefficient = stored_coefficient - model.params.pb * (
                weight * weight - 2 * model.integer_budget * weight
            )
        else:
            coefficient = stored_coefficient - 2 * model.params.pb * model.weights[i] * model.weights[j]
        if abs(coefficient) < 1e-18:
            continue
        if i == j:
            terms.append((variables[i], float(coefficient)))
        else:
            product = cp.NewBoolVar(f"z_{model.names[i]}_{model.names[j]}")
            cp.Add(product <= variables[i])
            cp.Add(product <= variables[j])
            cp.Add(product >= variables[i] + variables[j] - 1)
            terms.append((product, float(coefficient)))
            products += 1

    scaled_terms = [(variable, int(round(coefficient * objective_scale))) for variable, coefficient in terms]
    dropped = [i for i, ((_, original), (_, scaled)) in enumerate(zip(terms, scaled_terms)) if original != 0 and scaled == 0]
    if dropped:
        raise ValueError(
            "objective_scale zerou coeficientes; aumente a escala / scale zeroed coefficients; increase it / "
            "la escala anuló coeficientes; auméntela"
        )
    if sum(abs(coefficient) for _, coefficient in scaled_terms) >= 2 ** 63 - 1:
        raise ValueError("Coeficientes excedem int64; reduza objective_scale / coefficients exceed int64; reduce scale / coeficientes exceden int64; reduzca la escala")
    cp.Minimize(sum(coefficient * variable for variable, coefficient in scaled_terms))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit)
    solver.parameters.random_seed = int(seed)
    solver.parameters.num_search_workers = int(workers)
    solver.parameters.log_search_progress = bool(log_search)
    status_code = solver.Solve(cp)
    status = solver.StatusName(status_code)
    if status_code not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise SolverNoSolution(status, {
            "backend": "ortools.cp_sat", "ortools_version": str(ortools.__version__),
            "status": status, "optimality_proven": False,
            "time_limit_seconds": float(time_limit), "random_seed": int(seed),
            "workers": int(workers), "wall_seconds": time.perf_counter() - start,
            "solver_wall_seconds": float(solver.WallTime()),
            "objective_scale": int(objective_scale), "info": {},
        })

    bits = [int(solver.Value(variable)) for variable in variables]
    energy = qubo_energy(model, bits)
    objective_value = float(solver.ObjectiveValue())
    best_bound = float(solver.BestObjectiveBound())
    absolute_gap = max(0.0, objective_value - best_bound)
    relative_gap = absolute_gap / max(1.0, abs(objective_value))
    rounding_errors = [abs(original - scaled / objective_scale) for (_, original), (_, scaled) in zip(terms, scaled_terms)]
    metadata = {
        "backend": "ortools.cp_sat",
        "ortools_version": str(ortools.__version__),
        "status": status,
        "optimality_proven": bool(status_code == cp_model.OPTIMAL),
        "time_limit_seconds": float(time_limit),
        "random_seed": int(seed),
        "workers": int(workers),
        "wall_seconds": time.perf_counter() - start,
        "solver_wall_seconds": float(solver.WallTime()),
        "linearized_products": int(products),
        "cp_model_variables": int(len(variables) + products),
        "budget_handling": "hard_exact_quantized_equality_u_delta_zero",
        "budget_penalty_in_cp_objective": False,
        "constant_offset_excluded": float(model.offset),
        "objective_scale": int(objective_scale),
        "objective_coefficient_max_rounding_error": max(rounding_errors, default=0.0),
        "cp_objective_value_without_offset": objective_value / objective_scale,
        "cp_best_objective_bound_without_offset": best_bound / objective_scale,
        "objective_gap_absolute": absolute_gap / objective_scale,
        "objective_gap_relative": float(relative_gap),
        "recomputed_energy_qubo": energy,
        "info": {},
    }
    return [{"sample": dict(zip(model.names, bits)), "energy": energy}], metadata


def _solve_cpsat_hard_targets(
    model: QUBOModel,
    time_limit: float,
    seed: int,
    workers: int,
    objective_scale: int,
    log_search: bool,
) -> tuple[list[dict], dict]:
    """PT: CP-SAT da formulação corrigida, com metas duras e custo no objetivo.

    As igualdades de folga impõem as desigualdades de habitat de forma
    conservadora. As penalidades são exatamente zero nesse subespaço e ficam
    fora do objetivo. Apenas arestas de conectividade precisam de produtos z.
    EN: hard habitat equalities, optional budget, and explicit linear cost.
    ES: metas duras, presupuesto opcional y costo lineal explícito.
    """
    if not math.isfinite(time_limit) or time_limit <= 0:
        raise ValueError("time_limit positivo / positive time_limit / time_limit positivo")
    if isinstance(seed, bool) or seed < 0 or isinstance(workers, bool) or workers <= 0:
        raise ValueError("seed>=0 e workers>0 / seed>=0 and workers>0 / seed>=0 y workers>0")
    if isinstance(objective_scale, bool) or not isinstance(objective_scale, int) or objective_scale <= 0:
        raise ValueError("objective_scale inteiro positivo / positive integer / entero positivo")
    try:
        import ortools
        from ortools.sat.python import cp_model
    except ImportError as exc:
        raise RuntimeError(
            "CP-SAT requer OR-Tools / requires OR-Tools / requiere OR-Tools: "
            "python -m pip install -r requirements-cpsat.txt"
        ) from exc

    start = time.perf_counter()
    cp = cp_model.CpModel()
    variables = [cp.NewBoolVar(name) for name in model.names]
    linear_encoding = model.params.constraint_encoding == "linear_slack"
    for h, section in enumerate(model.habitat_slack_slices):
        coverage = sum(w * variables[i] for i, w in enumerate(model.habitat_weights[h]) if w)
        slack = sum((2 ** k) * variables[section.start + k] for k in range(section.stop - section.start))
        if linear_encoding:
            # PT: no CP-SAT as restrições são duras diretamente; as folgas do QUBO
            # ficam zeradas para manter o mesmo formato de amostra/auditoria.
            # EN: CP-SAT imposes hard constraints directly; QUBO slack bits are
            # fixed to zero to preserve the same sample/audit format.
            # ES: CP-SAT impone restricciones duras; las holguras QUBO quedan cero.
            cp.Add(coverage >= model.habitat_required[h])
            cp.Add(slack == 0)
        else:
            cp.Add(coverage - slack == model.habitat_required[h])
    if model.params.enforce_budget:
        section = model.budget_slack_slice
        cost = sum(w * variables[i] for i, w in enumerate(model.weights) if w)
        slack = sum((2 ** k) * variables[section.start + k] for k in range(section.stop - section.start))
        if linear_encoding:
            cp.Add(cost <= model.integer_budget)
            cp.Add(slack == 0)
        else:
            cp.Add(cost + slack == model.integer_budget)

    terms = []
    for i, cost in enumerate(model.costs):
        coefficient = model.params.cost_weight * cost / model.params.cost_scale
        coefficient -= model.params.beta_a * model.protected_neighbors[i]
        if coefficient:
            terms.append((variables[i], float(coefficient)))
    for i, j in model.edges:
        product = cp.NewBoolVar(f"z_{model.names[i]}_{model.names[j]}")
        cp.Add(product <= variables[i])
        cp.Add(product <= variables[j])
        cp.Add(product >= variables[i] + variables[j] - 1)
        terms.append((product, -float(model.params.beta_e)))

    scaled_terms = [(variable, int(round(coefficient * objective_scale))) for variable, coefficient in terms]
    if any(original != 0 and scaled == 0 for (_, original), (_, scaled) in zip(terms, scaled_terms)):
        raise ValueError("objective_scale zerou coeficientes; aumente a escala / scale zeroed coefficients; increase it / la escala anuló coeficientes; auméntela")
    if sum(abs(coefficient) for _, coefficient in scaled_terms) >= 2 ** 63 - 1:
        raise ValueError("Coeficientes excedem int64; reduza objective_scale / coefficients exceed int64; reduce scale / coeficientes exceden int64; reduzca la escala")
    cp.Minimize(sum(coefficient * variable for variable, coefficient in scaled_terms))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit)
    solver.parameters.random_seed = int(seed)
    solver.parameters.num_search_workers = int(workers)
    solver.parameters.log_search_progress = bool(log_search)
    status_code = solver.Solve(cp)
    status = solver.StatusName(status_code)
    base_metadata = {
        "backend": "ortools.cp_sat", "ortools_version": str(ortools.__version__),
        "status": status, "optimality_proven": bool(status_code == cp_model.OPTIMAL),
        "time_limit_seconds": float(time_limit), "random_seed": int(seed),
        "workers": int(workers), "wall_seconds": time.perf_counter() - start,
        "solver_wall_seconds": float(solver.WallTime()),
        "formulation": model.formulation_mode,
        "constraint_encoding": model.params.constraint_encoding,
        "linearized_products": len(model.edges),
        "cp_model_variables": len(variables) + len(model.edges),
        "hard_habitat_constraints": len(model.habitat_slack_slices),
        "budget_enforced": model.params.enforce_budget,
        "budget_penalty_in_cp_objective": False,
        "habitat_penalty_in_cp_objective": False,
        "habitat_penalty_in_cp_constraints": not linear_encoding,
        "budget_penalty_in_cp_constraints": not linear_encoding,
        "constant_offset_excluded": float(model.offset),
        "objective_scale": int(objective_scale), "info": {},
    }
    if status_code not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise SolverNoSolution(status, base_metadata)

    bits = [int(solver.Value(variable)) for variable in variables]
    energy = qubo_energy(model, bits)
    objective_value = float(solver.ObjectiveValue())
    best_bound = float(solver.BestObjectiveBound())
    absolute_gap = max(0.0, objective_value - best_bound)
    base_metadata.update({
        "objective_coefficient_max_rounding_error": max(
            (abs(original - scaled / objective_scale) for (_, original), (_, scaled) in zip(terms, scaled_terms)),
            default=0.0,
        ),
        "cp_objective_value_without_offset": objective_value / objective_scale,
        "cp_best_objective_bound_without_offset": best_bound / objective_scale,
        "objective_gap_absolute": absolute_gap / objective_scale,
        "objective_gap_relative": absolute_gap / max(1.0, abs(objective_value)),
        "recomputed_energy_qubo": energy,
    })
    return [{"sample": dict(zip(model.names, bits)), "energy": energy}], base_metadata


def complete_embedding_with_isolated_variables(embedding: dict, logical_labels, target_nodes) -> dict:
    """PT: atribui um qubit próprio a cada variável lógica isolada.

    O ``minorminer`` pode omitir nós sem arestas quando recebe apenas a lista de
    acoplamentos. Um embedding válido para o Ocean precisa cobrir **todas** as
    variáveis do BQM, inclusive folgas lineares desconectadas. A atribuição usa
    qubits físicos ainda não ocupados e falha antes de qualquer submissão se não
    houver espaço.

    EN: assign one physical qubit to every isolated logical variable. minorminer
    may omit edge-free nodes when given only couplers; a valid Ocean embedding
    must cover all BQM variables. Unassigned target qubits are used and failure
    occurs before submission. ES: asigna un qubit propio a variables aisladas;
    el embedding debe cubrir todas las variables y falla antes del envío.
    """
    completed = {label: list(chain) for label, chain in embedding.items()}
    used = {q for chain in completed.values() for q in chain}
    labels = list(logical_labels)
    missing = [label for label in labels if label not in completed]
    available = (node for node in target_nodes if node not in used)
    for label, node in zip(missing, available):
        completed[label] = [node]
        used.add(node)
    if len(completed) != len(labels):
        raise RuntimeError(
            "Topologia sem qubits livres para variáveis isoladas; nenhuma amostra submetida. / "
            "Topology lacks free qubits for isolated variables; no sample submitted. / "
            "La topología no tiene qubits libres para variables aisladas; no se envió ninguna muestra."
        )
    return completed


def embedding_statistics(embedding: dict, logical_variables: int) -> dict:
    """PT: qubits físicos e cadeias medem o custo de conectividade, não vantagem.
    EN: physical qubits and chains measure connectivity cost, not advantage.
    ES: qubits físicos y cadenas miden el costo de conectividad, no ventaja."""
    lengths = [len(chain) for chain in embedding.values()]
    physical = {q for chain in embedding.values() for q in chain}
    return {
        "physical_qubits": len(physical),
        "logical_variables_embedded": len(embedding),
        "isolated_variables_embedded": sum(len(chain) == 1 for chain in embedding.values()),
        "expansion_factor": len(physical) / logical_variables if logical_variables else None,
        "mean_chain_length": sum(lengths) / len(lengths) if lengths else 0.0,
        "max_chain_length": max(lengths, default=0),
    }


def serialize_embedding(embedding: dict) -> dict:
    """PT: JSON preserva nomes lógicos e transforma qubits tupla em listas.
    EN: JSON preserves logical names and converts tuple qubits to lists.
    ES: JSON conserva nombres lógicos y convierte qubits tupla en listas."""
    return {str(name): [list(q) if isinstance(q, tuple) else q for q in chain] for name, chain in embedding.items()}


def deserialize_embedding(payload: dict) -> dict:
    """PT: restaura qubits compostos como tuplas exigidas pelo Ocean.
    EN: restore composite qubits as tuples required by Ocean.
    ES: restaura qubits compuestos como tuplas requeridas por Ocean."""
    return {name: [tuple(q) if isinstance(q, list) else q for q in chain] for name, chain in payload.items()}


def embedding_fingerprint(model: QUBOModel, qpu) -> str:
    """PT: identifica grafo lógico e topologia alvo antes de reutilizar cache.
    EN: identify logical graph and target topology before reusing cache.
    ES: identifica grafo lógico y topología destino antes de reutilizar caché."""
    logical = sorted((min(u, v), max(u, v)) for u, v in model.to_bqm().quadratic)
    target_nodes = sorted(map(repr, qpu.nodelist))
    target_edges = sorted(tuple(sorted((repr(u), repr(v)))) for u, v in qpu.edgelist)
    payload = {
        "variables": model.names, "logical_edges": logical,
        "solver": getattr(getattr(qpu, "solver", None), "name", None),
        "nodes": target_nodes, "edges": target_edges,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:24]


def find_or_load_embedding(model: QUBOModel, qpu, cache_dir: str | Path | None = None, seed: int = 42, timeout: int = 180, threads: int = 4) -> tuple[dict, dict]:
    """PT: encontra minor embedding com semente, tempo limite e cache opcional.
    EN: find a minor embedding with seed, timeout and optional cache.
    ES: encuentra minor embedding con semilla, límite de tiempo y caché opcional.

    Importante / Important / Importante: nenhum ``sample`` é chamado aqui.
    """
    try:
        import minorminer
    except ImportError as exc:
        raise RuntimeError("minorminer ausente; instale requirements.txt / missing; install requirements.txt / ausente; instale requirements.txt") from exc
    fingerprint = embedding_fingerprint(model, qpu)
    cache_file = Path(cache_dir) / f"{fingerprint}.json" if cache_dir else None
    if cache_file and cache_file.exists():
        payload = json.loads(cache_file.read_text(encoding="utf-8"))
        embedding = deserialize_embedding(payload["embedding"])
        stats = payload["statistics"]
        stats.update({"found": True, "cache_hit": True, "fingerprint": fingerprint, "search_seconds": 0.0})
        return embedding, stats
    logical_edges = list(model.to_bqm().quadratic)
    target = qpu.to_networkx_graph()
    start = time.perf_counter()
    embedding = minorminer.find_embedding(
        logical_edges, target, random_seed=seed, timeout=timeout, threads=threads
    )
    elapsed = time.perf_counter() - start
    if embedding:
        embedding = complete_embedding_with_isolated_variables(embedding, model.names, qpu.nodelist)
    stats = {
        "found": bool(embedding), "cache_hit": False, "fingerprint": fingerprint,
        "search_seconds": elapsed, "seed": seed, "timeout_seconds": timeout, "threads": threads,
        "target_solver": getattr(getattr(qpu, "solver", None), "name", None),
        "target_nodes": len(qpu.nodelist), "target_edges": len(qpu.edgelist),
    }
    if not embedding:
        return {}, stats
    stats.update(embedding_statistics(embedding, len(model.names)))
    if cache_file:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        temporary = cache_file.with_suffix(".tmp")
        temporary.write_text(json.dumps({"embedding": serialize_embedding(embedding), "statistics": stats}, indent=2), encoding="utf-8")
        temporary.replace(cache_file)
    return embedding, stats


def qpu_access_us(info: dict | None) -> float:
    """PT: aceita os dois locais usados por versões diferentes do Ocean.
    EN: accept both locations used by different Ocean versions.
    ES: acepta las dos ubicaciones usadas por distintas versiones de Ocean."""
    info = info or {}
    timing = info.get("timing") or {}
    return float(info.get("qpu_access_time", timing.get("qpu_access_time", 0.0)) or 0.0)


def solve_qpu_batch(model: QUBOModel, reads: int, seed: int, cache_dir: str | Path | None = None, embedding_timeout: int = 180, embedding_threads: int = 4, chain_strength: float | None = None, annealing_time_us: float | None = None, qpu=None) -> tuple[list[dict], dict]:
    """PT: um lote de QPU com embedding fixo; ``reads`` é o tamanho deste lote.
    EN: one QPU batch with fixed embedding; ``reads`` is this batch size.
    ES: un lote de QPU con embedding fijo; ``reads`` es el tamaño de este lote."""
    if reads <= 0 or seed < 0 or embedding_timeout <= 0 or embedding_threads <= 0:
        raise ValueError("Parâmetros QPU inválidos / Invalid QPU parameters / Parámetros QPU inválidos")
    if chain_strength is not None and chain_strength <= 0:
        raise ValueError("chain_strength positivo / positive / positivo")
    if qpu is None:
        try:
            from dwave.system import DWaveSampler
        except ImportError as exc:
            raise RuntimeError("dwave-system ausente; instale requirements.txt / missing; install requirements.txt / ausente; instale requirements.txt") from exc
        # A criação do cliente pode consultar credenciais, mas não submete trabalho.
        # Client creation may check credentials, but submits no job.
        # La creación del cliente puede consultar credenciales, pero no envía trabajos.
        qpu = DWaveSampler()
    embedding, embedding_stats = find_or_load_embedding(
        model, qpu, cache_dir, seed=seed, timeout=embedding_timeout, threads=embedding_threads
    )
    if not embedding:
        raise RuntimeError(
            "Minor embedding não encontrado; nenhuma amostra foi submetida. / "
            "Minor embedding not found; no sample was submitted. / "
            "Minor embedding no encontrado; no se envió ninguna muestra."
        )
    try:
        from dwave.system import FixedEmbeddingComposite
    except ImportError as exc:
        raise RuntimeError("dwave-system ausente / missing / ausente") from exc
    sampler = FixedEmbeddingComposite(qpu, embedding)
    kwargs: dict[str, Any] = {"num_reads": reads}
    if chain_strength is not None:
        kwargs["chain_strength"] = chain_strength
    if annealing_time_us is not None:
        kwargs["annealing_time"] = float(annealing_time_us)
    start = time.perf_counter()
    response = sampler.sample(model.to_bqm(), **kwargs)
    wall = time.perf_counter() - start
    records = _records_from_sampleset(model, response)
    chain_breaks = []
    # PT: algumas versões/compostos não expõem o campo; nesse caso, omitir a métrica.
    # EN: some versions/composites do not expose the field; omit the metric then.
    # ES: algunas versiones/compuestos no exponen el campo; en ese caso, omitir la métrica.
    dtype = getattr(getattr(response, "record", None), "dtype", None)
    if dtype is not None and "chain_break_fraction" in (dtype.names or ()):
        for datum in response.data(fields=["chain_break_fraction"], sorted_by=None):
            chain_breaks.append(float(datum.chain_break_fraction))
    metadata = {
        "backend": "DWaveSampler+FixedEmbeddingComposite", "wall_seconds": wall,
        "qpu_access_us": qpu_access_us(response.info), "info": _json_safe_info(response.info),
        "embedding": embedding_stats, "chain_strength": chain_strength,
        "annealing_time_us": annealing_time_us,
        "mean_chain_break_fraction": sum(chain_breaks) / len(chain_breaks) if chain_breaks else None,
        "max_chain_break_fraction": max(chain_breaks) if chain_breaks else None,
        "reads_with_chain_breaks": sum(v > 0 for v in chain_breaks) if chain_breaks else None,
    }
    return records, metadata


def solve_hybrid(model: QUBOModel, time_limit: float | None = None, label: str | None = None) -> tuple[list[dict], dict]:
    """PT: LeapHybridBQMSampler recebe o BQM inteiro e não usa minor embedding local.
    EN: LeapHybridBQMSampler receives the whole BQM and uses no local minor embedding.
    ES: LeapHybridBQMSampler recibe el BQM completo y no usa minor embedding local.

    ``num_reads`` não é um parâmetro desse serviço; há uma chamada por semente.
    ``num_reads`` is not a service parameter; there is one call per seed.
    ``num_reads`` no es parámetro del servicio; hay una llamada por semilla.
    """
    if time_limit is not None and time_limit <= 0:
        raise ValueError("time_limit positivo / positive / positivo")
    try:
        from dwave.system import LeapHybridBQMSampler
    except ImportError as exc:
        raise RuntimeError("dwave-system ausente; instale requirements.txt / missing; install requirements.txt / ausente; instale requirements.txt") from exc
    sampler = LeapHybridBQMSampler()
    kwargs: dict[str, Any] = {}
    if time_limit is not None:
        kwargs["time_limit"] = float(time_limit)
    if label:
        kwargs["label"] = str(label)[:1024]
    start = time.perf_counter()
    response = sampler.sample(model.to_bqm(), **kwargs)
    wall = time.perf_counter() - start
    records = _records_from_sampleset(model, response)
    return records, {
        "backend": "LeapHybridBQMSampler", "wall_seconds": wall,
        "qpu_access_us": qpu_access_us(response.info), "info": _json_safe_info(response.info),
        "time_limit_seconds": time_limit,
    }
