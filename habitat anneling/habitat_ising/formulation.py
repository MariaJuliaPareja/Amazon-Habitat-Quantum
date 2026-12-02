"""Formulação QUBO–Ising / QUBO–Ising formulation / Formulación QUBO–Ising.

PT: a convenção QUBO é x'Qx, com cada par i<j armazenado uma única vez.
EN: the QUBO convention is x'Qx, storing each pair i<j exactly once.
ES: la convención QUBO es x'Qx, guardando cada par i<j una sola vez.

H = sum_h alpha_h r_h² - beta_E S_E - beta_A S_A + P_B u_Delta².
A constante é mantida separadamente para permitir conferência numérica.
The constant is kept separately for numerical verification.
La constante se mantiene separada para la verificación numérica.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Iterable, Sequence

from .data import Instance

QKey = tuple[int, int]


@dataclass(frozen=True)
class Parameters:
    """PT: pesos do Hamiltonian; ``alpha`` é normalizado para soma um.
    EN: Hamiltonian weights; ``alpha`` is normalized to sum to one.
    ES: pesos del Hamiltoniano; ``alpha`` se normaliza para sumar uno."""

    delta: float = 50.0
    lambda_: float = 0.5
    alpha: tuple[float, ...] = (0.25, 0.25, 0.25, 0.25)
    pb: float | None = None
    beta_e: float | None = None
    beta_a: float | None = None

    def to_dict(self) -> dict:
        """PT/EN/ES: representação JSON / JSON representation / representación JSON."""
        return asdict(self)


def default_pb(inst: Instance) -> float:
    """PT: pontos iniciais calibrados apenas para small/medium; large é heurístico.
    EN: initial values calibrated only for small/medium; large is heuristic.
    ES: valores iniciales calibrados solo para small/medium; large es heurístico."""
    return {"small": 0.002, "medium": 0.0005}.get(inst.tier, 0.0005)


def normalize_parameters(inst: Instance, params: Parameters | None = None, **overrides) -> Parameters:
    """PT: valida também chamadas de notebook, não apenas argumentos da CLI.
    EN: validate notebook calls too, not only CLI arguments.
    ES: valida también llamadas de notebook, no solo argumentos de CLI."""
    if params is None:
        params = Parameters()
    values = params.to_dict()
    unknown = set(overrides) - set(values)
    if unknown:
        raise ValueError(f"Parâmetros desconhecidos / Unknown parameters / Parámetros desconocidos: {sorted(unknown)}")
    values.update({k: v for k, v in overrides.items() if v is not None})
    try:
        delta = float(values["delta"])
        lambda_ = float(values["lambda_"])
        alpha = tuple(float(v) for v in values["alpha"])
    except (TypeError, ValueError) as exc:
        raise ValueError("Pesos inválidos / Invalid weights / Pesos inválidos") from exc
    pb = default_pb(inst) if values["pb"] is None else float(values["pb"])
    if not math.isfinite(delta) or delta <= 0:
        raise ValueError("delta deve ser positivo / must be positive / debe ser positivo")
    if not math.isfinite(lambda_) or lambda_ < 0:
        raise ValueError("lambda_ deve ser não negativo / must be non-negative / debe ser no negativo")
    if len(alpha) != inst.h:
        raise ValueError(f"alpha precisa de / needs / necesita {inst.h} valores")
    if any(not math.isfinite(a) or a < 0 for a in alpha) or sum(alpha) <= 0:
        raise ValueError("alpha deve ser finito, não negativo e ter soma positiva / alpha must be finite, non-negative and have positive sum / alpha debe ser finito, no negativo y tener suma positiva")
    if not math.isfinite(pb) or pb <= 0:
        raise ValueError("pb deve ser positivo / must be positive / debe ser positivo")
    alpha = tuple(a / sum(alpha) for a in alpha)
    denominator = len(inst.edges) + sum(inst.protected_neighbors)
    beta_default = lambda_ / denominator if denominator else 0.0
    beta_e = beta_default if values["beta_e"] is None else float(values["beta_e"])
    beta_a = beta_default if values["beta_a"] is None else float(values["beta_a"])
    if any(not math.isfinite(b) or b < 0 for b in (beta_e, beta_a)):
        raise ValueError("betas devem ser não negativos / betas must be non-negative / betas deben ser no negativos")
    return Parameters(delta, lambda_, alpha, pb, beta_e, beta_a)


def quantization(inst: Instance, delta: float) -> tuple[list[int], int, int]:
    """PT: arredonda custos para cima e orçamento para baixo (conservador).
    EN: round costs up and budget down (conservative).
    ES: redondea costos hacia arriba y presupuesto hacia abajo (conservador).

    Retorna / Returns / Devuelve: pesos inteiros, orçamento inteiro e nº de folgas.
    """
    if delta <= 0 or not math.isfinite(delta):
        raise ValueError("delta inválido / invalid / inválido")
    # A pequena tolerância evita ceil(0.30000000000000004)=1 em valores exatos.
    # The tolerance prevents floating-point noise from adding an integer unit.
    # La tolerancia evita una unidad entera extra por ruido de punto flotante.
    eps = 1e-12
    weights = [max(0, math.ceil(c / delta - eps)) for c in inst.costs]
    budget = max(0, math.floor(inst.budget / delta + eps))
    m = max(1, math.ceil(math.log2(budget + 1))) if budget >= 0 else 1
    return weights, budget, m


def variable_names(n: int, m: int) -> tuple[str, ...]:
    """PT: x_i seleciona célula; y_k representa a folga inteira em binário.
    EN: x_i selects a cell; y_k encodes integer slack in binary.
    ES: x_i selecciona una celda; y_k codifica la holgura entera en binario."""
    return tuple([f"x{i}" for i in range(n)] + [f"y{k}" for k in range(m)])


@dataclass
class QUBOModel:
    """PT: Q, constante e metadados necessários para decodificar amostras.
    EN: Q, offset and metadata required to decode samples.
    ES: Q, constante y metadatos necesarios para decodificar muestras."""

    qubo: dict[QKey, float]
    offset: float
    names: tuple[str, ...]
    weights: list[int]
    integer_budget: int
    residuals: list[float]
    b: list[list[float]]
    params: Parameters
    instance_name: str
    tier: str

    @property
    def n(self) -> int:
        return len(self.weights)

    @property
    def m(self) -> int:
        return len(self.names) - self.n

    @property
    def num_couplers(self) -> int:
        return sum(1 for (i, j), q in self.qubo.items() if i != j and abs(q) > 0)

    def to_bqm(self):
        """PT: cria BQM somente quando o solver precisa de ``dimod``.
        EN: create a BQM only when a solver needs ``dimod``.
        ES: crea un BQM solo cuando un solver necesita ``dimod``."""
        try:
            import dimod
        except ImportError as exc:
            raise RuntimeError("Instale / Install / Instale: pip install -r requirements.txt") from exc
        linear = {self.names[i]: self.qubo.get((i, i), 0.0) for i in range(len(self.names))}
        quadratic = {(self.names[i], self.names[j]): q for (i, j), q in self.qubo.items() if i != j and q != 0}
        return dimod.BinaryQuadraticModel(linear, quadratic, self.offset, dimod.BINARY)

    def summary(self) -> dict:
        """PT: recursos lógicos, não uma promessa de recursos físicos.
        EN: logical resources, not a promise of physical resources.
        ES: recursos lógicos, no una promesa de recursos físicos."""
        return {
            "instance": self.instance_name, "tier": self.tier,
            "selection_variables": self.n, "slack_variables": self.m,
            "logical_variables": len(self.names), "nonzero_couplers": self.num_couplers,
            "offset": self.offset, "parameters": self.params.to_dict(),
            "integer_budget": self.integer_budget,
        }


def _add(qubo: dict[QKey, float], i: int, j: int, value: float) -> None:
    """PT: acumula e remove zeros para não confundir densidade com estrutura.
    EN: accumulate and prune zeros so density reflects actual structure.
    ES: acumula y elimina ceros para reflejar la estructura real."""
    if i > j:
        i, j = j, i
    qubo[i, j] = qubo.get((i, j), 0.0) + value
    if abs(qubo[i, j]) < 1e-18:
        del qubo[i, j]


def build_qubo(inst: Instance, params: Parameters | None = None, **overrides) -> QUBOModel:
    """PT: expande cobertura, conectividade e orçamento sem bucles externos.
    EN: expand coverage, connectivity and budget without external loops.
    ES: expande cobertura, conectividad y presupuesto sin bucles externos."""
    p = normalize_parameters(inst, params, **overrides)
    weights, integer_budget, m = quantization(inst, p.delta)
    names = variable_names(inst.n, m)
    residuals = [t - a for t, a in zip(inst.targets, inst.protected_areas)]
    if any(r <= 0 or not math.isfinite(r) for r in residuals):
        raise ValueError("Toda meta precisa de R_h>0 / Every target needs R_h>0 / Cada meta necesita R_h>0")
    b = [[inst.areas[i][h] / residuals[h] for h in range(inst.h)] for i in range(inst.n)]
    qubo: dict[QKey, float] = {}
    offset = float(sum(p.alpha))
    # PT: cobertura alpha_h(1-sum_i b_ih x_i)²; usa x_i²=x_i.
    # EN: coverage alpha_h(1-sum_i b_ih x_i)²; use x_i²=x_i.
    # ES: cobertura alpha_h(1-sum_i b_ih x_i)²; usa x_i²=x_i.
    for h in range(inst.h):
        for i in range(inst.n):
            _add(qubo, i, i, p.alpha[h] * (b[i][h] ** 2 - 2 * b[i][h]))
            for j in range(i + 1, inst.n):
                _add(qubo, i, j, 2 * p.alpha[h] * b[i][h] * b[j][h])
    for i, j in inst.edges:
        _add(qubo, i, j, -p.beta_e)
    for i, count in enumerate(inst.protected_neighbors):
        _add(qubo, i, i, -p.beta_a * count)
    # PT: orçamento P_B(sum_i w_i x_i + sum_k 2^k y_k - B_int)².
    # EN: budget P_B(sum_i w_i x_i + sum_k 2^k y_k - B_int)².
    # ES: presupuesto P_B(sum_i w_i x_i + sum_k 2^k y_k - B_int)².
    budget_weights = weights + [2 ** k for k in range(m)]
    offset += p.pb * integer_budget ** 2
    for i, wi in enumerate(budget_weights):
        _add(qubo, i, i, p.pb * (wi * wi - 2 * integer_budget * wi))
        for j in range(i + 1, len(budget_weights)):
            _add(qubo, i, j, 2 * p.pb * wi * budget_weights[j])
    return QUBOModel(qubo, offset, names, weights, integer_budget, residuals, b, p, inst.name, inst.tier)


def bits_from_sample(sample: dict, names: Sequence[str]) -> list[int]:
    """PT: aceita amostras com nomes ou índices e exige bits completos.
    EN: accept name/index samples and require all bits.
    ES: acepta muestras con nombres/índices y exige todos los bits."""
    bits = []
    for i, name in enumerate(names):
        value = sample.get(name, sample.get(i))
        if value is None:
            raise ValueError(f"Variável ausente / Missing variable / Variable ausente: {name}")
        bit = int(round(float(value)))
        if bit not in (0, 1) or abs(float(value) - bit) > 1e-8:
            raise ValueError(f"Amostra não binária / Non-binary sample / Muestra no binaria: {name}={value}")
        bits.append(bit)
    return bits


def qubo_energy(model: QUBOModel, bits: Sequence[int], include_offset: bool = True) -> float:
    """PT: energia x'Qx (+constante). EN: x'Qx energy (+constant).
    ES: energía x'Qx (+constante)."""
    if len(bits) != len(model.names):
        raise ValueError("Vetor com tamanho errado / Wrong vector length / Vector de longitud incorrecta")
    # PT: math.fsum evita perda catastrófica quando constantes grandes das
    # penalidades são canceladas por termos de sinal oposto.
    # EN: stable summation prevents catastrophic cancellation of penalties.
    # ES: suma estable evita cancelación catastrófica de las penalidades.
    terms = [q * bits[i] * bits[j] for (i, j), q in model.qubo.items()]
    if include_offset:
        terms.append(model.offset)
    return float(math.fsum(terms))


def hamiltonian_energy(inst: Instance, model: QUBOModel, bits: Sequence[int]) -> float:
    """PT: Hamiltonian completo da formulação suave ou de metas duras.
    EN: full Hamiltonian for the soft or hard-target formulation.
    ES: Hamiltoniano completo de la formulación suave o de metas duras."""
    if getattr(model, "formulation_mode", "soft") == "hard_targets_cost_connectivity":
        from .hard_targets import hard_target_energy
        return hard_target_energy(inst, model, bits)
    x = bits[:inst.n]
    y = bits[inst.n:]
    p = model.params
    coverage = sum(
        p.alpha[h] * (1.0 - sum(model.b[i][h] * x[i] for i in range(inst.n))) ** 2
        for h in range(inst.h)
    )
    se = sum(x[i] * x[j] for i, j in inst.edges)
    sa = sum(count * x[i] for i, count in enumerate(inst.protected_neighbors))
    u = sum(w * bit for w, bit in zip(model.weights, x))
    u += sum((2 ** k) * y[k] for k in range(model.m)) - model.integer_budget
    return float(coverage - p.beta_e * se - p.beta_a * sa + p.pb * u * u)


def qubo_to_ising(model: QUBOModel) -> tuple[dict[int, float], dict[tuple[int, int], float], float]:
    """PT: x=(1+s)/2, logo h_i=q_i/2+sum_j Q_ij/4 e J_ij=Q_ij/4.
    EN: x=(1+s)/2, hence h_i=q_i/2+sum_j Q_ij/4 and J_ij=Q_ij/4.
    ES: x=(1+s)/2, por tanto h_i=q_i/2+sum_j Q_ij/4 y J_ij=Q_ij/4."""
    h = {i: 0.0 for i in range(len(model.names))}
    j_couplers: dict[tuple[int, int], float] = {}
    ising_offset = model.offset
    for (i, j), q in model.qubo.items():
        if i == j:
            h[i] += q / 2.0
            ising_offset += q / 2.0
        else:
            h[i] += q / 4.0
            h[j] += q / 4.0
            j_couplers[i, j] = q / 4.0
            ising_offset += q / 4.0
    return h, j_couplers, float(ising_offset)


def ising_energy(h: dict[int, float], couplers: dict[tuple[int, int], float], offset: float, spins: Sequence[int]) -> float:
    """PT: H=s'hs+s'Js+constante, com s∈{-1,+1}.
    EN: H=s'hs+s'Js+constant, with s∈{-1,+1}.
    ES: H=s'hs+s'Js+constante, con s∈{-1,+1}."""
    terms = [offset]
    terms.extend(h[i] * spins[i] for i in h)
    terms.extend(j * spins[i] * spins[k] for (i, k), j in couplers.items())
    return float(math.fsum(terms))


def coverage_metrics(inst: Instance, model: QUBOModel, x: Sequence[int]) -> dict:
    """PT: retorna D_hab, S_E, S_A, K_loc e F_lambda sem a penalidade.
    EN: return D_hab, S_E, S_A, K_loc and F_lambda without penalty.
    ES: devuelve D_hab, S_E, S_A, K_loc y F_lambda sin penalización."""
    residuals = [1.0 - sum(model.b[i][h] * x[i] for i in range(inst.n)) for h in range(inst.h)]
    d = sum(a * r * r for a, r in zip(model.params.alpha, residuals))
    se = sum(x[i] * x[j] for i, j in inst.edges)
    sa = sum(count * x[i] for i, count in enumerate(inst.protected_neighbors))
    denominator = len(inst.edges) + sum(inst.protected_neighbors)
    k = (se + sa) / denominator if denominator else 0.0
    return {
        "residuals": residuals, "coverage_term": float(d),
        "selected_adjacencies": int(se), "protected_contacts": int(sa),
        "connectivity": float(k), "objective_without_budget": float(d - model.params.lambda_ * k),
    }


def evaluate_sample(inst: Instance, model: QUBOModel, sample: dict, energy: float | None = None) -> dict:
    """PT: separa factibilidade original e exatidão das restrições quantizadas.
    EN: separate original feasibility from exact quantized-constraint satisfaction.
    ES: separa factibilidad original y cumplimiento exacto de restricciones cuantizadas."""
    if getattr(model, "formulation_mode", "soft") == "hard_targets_cost_connectivity":
        from .hard_targets import evaluate_hard_target_sample
        return evaluate_hard_target_sample(inst, model, sample, energy)
    bits = bits_from_sample(sample, model.names)
    x, y = bits[:inst.n], bits[inst.n:]
    cost = sum(c * bit for c, bit in zip(inst.costs, x))
    slack = sum((2 ** k) * bit for k, bit in enumerate(y))
    u = sum(w * bit for w, bit in zip(model.weights, x)) + slack - model.integer_budget
    result = {
        "sample": dict(zip(model.names, bits)), "cells": inst.plan_to_cells(x),
        "cost": float(cost), "budget": inst.budget,
        "budget_feasible": bool(cost <= inst.budget + 1e-8),
        "integer_residual": int(u), "quantized_exact": bool(u == 0),
        "energy_qubo": qubo_energy(model, bits),
        "energy_hamiltonian": hamiltonian_energy(inst, model, bits),
    }
    result.update(coverage_metrics(inst, model, x))
    if energy is not None:
        result["energy_reported"] = float(energy)
        result["energy_difference"] = float(energy) - result["energy_qubo"]
    return result


def repaired_slack_sample(model: QUBOModel, sample: dict) -> dict | None:
    """PT: repara somente ``y``; os bits ``x`` do solver nunca são alterados.

    Para um x fixo, a folga exata é ``B_int-sum_i w_i x_i``. Se esse inteiro
    estiver no intervalo representável, sua codificação binária anula u_Δ.
    Retorna ``None`` quando não existe reparo exato. A amostra original não é
    modificada e a energia reparada é recalculada, nunca copiada do solver.

    EN: repair only ``y``; solver-selected ``x`` bits are never changed. Return
    ``None`` if no exact representable slack exists. The original is preserved.
    ES: repara solo ``y``; nunca cambia ``x``. Devuelve ``None`` si no existe
    una holgura exacta representable y conserva la muestra original.
    """
    if getattr(model, "formulation_mode", "soft") == "hard_targets_cost_connectivity":
        from .hard_targets import repair_hard_target_slack
        return repair_hard_target_slack(model, sample)
    bits = bits_from_sample(sample, model.names)
    x = bits[:model.n]
    required = model.integer_budget - sum(w * bit for w, bit in zip(model.weights, x))
    maximum = (1 << model.m) - 1
    if required < 0 or required > maximum:
        return None
    y = [(required >> k) & 1 for k in range(model.m)]
    repaired = x + y
    return {
        "sample": dict(zip(model.names, repaired)),
        "energy": qubo_energy(model, repaired),
        "changed": repaired != bits,
        "required_integer_slack": int(required),
    }


def _verified_evaluation(record: dict, tolerance: float = 1e-7) -> bool:
    """PT/EN/ES: verifica todas as restrições ativas e energias consistentes."""
    energies = [record["energy_qubo"], record["energy_hamiltonian"]]
    if not all(math.isfinite(v) for v in energies):
        return False
    scale = max(1.0, abs(record["energy_hamiltonian"]))
    # PT: restrições continuam exatas; somente a comparação de energia considera
    # o cancelamento de constantes grandes na representação QUBO em float64.
    energy_tolerance = tolerance * scale + 1e-12 * record.get("energy_cancellation_scale", 0.0)
    consistent = abs(record["energy_qubo"] - record["energy_hamiltonian"]) <= energy_tolerance
    if "energy_reported" in record:
        consistent = consistent and abs(record["energy_difference"]) <= energy_tolerance
    budget_ok = True
    if record.get("budget_enforced", True):
        budget_ok = record["budget_feasible"] and record["quantized_exact"]
    habitats_ok = record.get("all_habitat_targets_met", True) and record.get("quantized_habitats_exact", True)
    return bool(budget_ok and habitats_ok and consistent)


def summarize_samples(inst: Instance, model: QUBOModel, samples: Iterable[dict]) -> dict:
    """PT: preserva leituras cruas e acrescenta candidatos verificados/reparados.

    ``best_verified`` exige as restrições ativas e energias consistentes. No modo
    corrigido, isso inclui as quatro metas originais e as igualdades quantizadas;
    o orçamento só é exigido quando ativado. No legado, exige orçamento original
    e u_Δ=0. O reparo analítico altera somente folgas e mantém x. ``all_samples``
    contém as leituras originais; ``verified_sample_details`` liga cada reparo ao
    índice de sua leitura original. Nenhuma infração é removida das métricas.

    EN: preserve raw reads and add verified/repaired candidates. The analytic
    repair changes slack only. Raw violations remain visible in all metrics.
    ES: conserva lecturas crudas y añade candidatos verificados/reparados. La
    reparación cambia solo la holgura; ninguna infracción desaparece.
    """
    raw_samples = list(samples)
    evaluated = [
        evaluate_sample(inst, model, s["sample"], s.get("energy", s.get("energy_reported")))
        for s in raw_samples
    ]
    if not evaluated:
        raise ValueError("Nenhuma amostra / No samples / No hay muestras")
    best_energy = min(evaluated, key=lambda r: (r["energy_hamiltonian"], r["cost"], r["cells"]))
    feasible = [r for r in evaluated if r["budget_feasible"]]
    exact = [r for r in evaluated if r["quantized_exact"]]
    verified_candidates = []
    repaired_reads = 0
    unrepairable_reads = 0
    for index, raw in enumerate(evaluated):
        repair = repaired_slack_sample(model, raw["sample"])
        raw["slack_repair"] = {
            "possible": repair is not None,
            "required": repair is not None and repair["changed"],
            "original_integer_residual": raw["integer_residual"],
            "repaired_integer_residual": 0 if repair is not None else None,
        }
        if repair is None:
            unrepairable_reads += 1
            continue
        candidate = evaluate_sample(inst, model, repair["sample"]) if repair["changed"] else raw
        if repair["changed"]:
            repaired_reads += 1
            candidate["provenance"] = {
                "source": "deterministic_slack_repair",
                "source_read_index": index,
                "original_integer_residual": raw["integer_residual"],
                "original_energy_hamiltonian": raw["energy_hamiltonian"],
            }
        else:
            candidate["provenance"] = {"source": "solver_raw", "source_read_index": index}
        if _verified_evaluation(candidate):
            verified_candidates.append(candidate)
    best_feasible = min(feasible, key=lambda r: (r["objective_without_budget"], r["cost"], r["cells"])) if feasible else None
    best_verified = min(
        verified_candidates, key=lambda r: (r["objective_without_budget"], r["cost"], r["cells"])
    ) if verified_candidates else None
    if best_verified and best_verified["provenance"]["source"] == "deterministic_slack_repair":
        # PT: o melhor resultado fica autocontido; a lista completa usa o índice.
        # EN: keep the selected result self-contained; the full list uses indices.
        # ES: el mejor resultado es autocontenido; la lista completa usa índices.
        source = evaluated[best_verified["provenance"]["source_read_index"]]
        best_verified = dict(best_verified)
        best_verified["repair_audit"] = {
            "x_cells_unchanged": best_verified["cells"] == source["cells"],
            "original_sample": source["sample"],
            "repaired_sample": best_verified["sample"],
            "original_integer_residual": source["integer_residual"],
            "repaired_integer_residual": best_verified["integer_residual"],
        }
    return {
        "reads": len(evaluated), "budget_feasible_reads": len(feasible),
        "quantized_exact_reads": len(exact),
        "raw_verified_reads": sum(_verified_evaluation(r) for r in evaluated),
        "slack_repaired_reads": repaired_reads,
        "slack_unrepairable_reads": unrepairable_reads,
        "verified_candidates": len(verified_candidates),
        "verified_candidate_rate": len(verified_candidates) / len(evaluated),
        "raw_verified_rate": sum(_verified_evaluation(r) for r in evaluated) / len(evaluated),
        "best_by_energy": best_energy, "best_budget_feasible": best_feasible,
        "best_verified": best_verified,
        "best_feasible_by_energy": min(feasible, key=lambda r: (r["energy_hamiltonian"], r["cost"])) if feasible else None,
        "best_verified_by_energy": min(verified_candidates, key=lambda r: (r["energy_hamiltonian"], r["cost"])) if verified_candidates else None,
        "verified_sample_details": verified_candidates,
        "all_samples": evaluated,
    }


def assert_consistent(inst: Instance, model: QUBOModel, bits: Sequence[int], tolerance: float = 1e-9) -> None:
    """PT: verifica QUBO=H e Ising=H; útil em testes e notebooks.
    EN: verify QUBO=H and Ising=H; useful in tests and notebooks.
    ES: verifica QUBO=H e Ising=H; útil en pruebas y notebooks."""
    direct = hamiltonian_energy(inst, model, bits)
    quadratic = qubo_energy(model, bits)
    h, j, offset = qubo_to_ising(model)
    spins = [2 * int(bit) - 1 for bit in bits]
    ising = ising_energy(h, j, offset, spins)
    cancellation = abs(model.offset) if getattr(model, "formulation_mode", "soft") == "hard_targets_cost_connectivity" else 0.0
    allowed = tolerance * max(1.0, abs(direct)) + 1e-12 * cancellation
    if max(abs(direct - quadratic), abs(direct - ising)) > allowed:
        raise AssertionError(f"Inconsistência / Inconsistency / Inconsistencia: H={direct}, QUBO={quadratic}, Ising={ising}")
