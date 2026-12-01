"""Metas duras, custo e conectividade / Hard targets, cost and connectivity /
Metas duras, costo y conectividad.

PT: formulação corrigida. O custo é minimizado e a conectividade maximizada;
as quatro áreas mínimas são restrições, não desvios quadráticos do objetivo.
EN: corrected formulation. Cost is minimized and connectivity maximized; all
habitat area minima are constraints, not quadratic deviations in the objective.
ES: formulación corregida. El costo se minimiza y la conectividad se maximiza;
las áreas mínimas son restricciones, no desviaciones cuadráticas del objetivo.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Sequence

from .data import Instance
from .formulation import QUBOModel, _add, bits_from_sample, qubo_energy


ENCODING_ALIASES = {
    "linear_slack": "linear_slack", "linear": "linear_slack",
    "folga_linear": "linear_slack", "holgura_lineal": "linear_slack",
    "squared_slack": "squared_slack", "squared": "squared_slack",
    "quadratic_slack": "squared_slack", "quadratic": "squared_slack",
    "quadrado": "squared_slack", "g_h_squared": "squared_slack",
}


@dataclass(frozen=True)
class HardTargetParameters:
    """PT/EN/ES: pesos da formulação corrigida / corrected weights / pesos corregidos."""

    delta: float = 50.0
    area_delta: float = 0.01
    lambda_: float = 0.5
    cost_weight: float = 1.0
    cost_scale: float | None = None
    ph: float | None = None
    pb: float | None = None
    beta_e: float | None = None
    beta_a: float | None = None
    enforce_budget: bool = False
    constraint_encoding: str = "linear_slack"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class HardTargetQUBOModel(QUBOModel):
    """PT: QUBO com folgas independentes por habitat e orçamento opcional.

    No modo padrão ``linear_slack``, a folga binária representa o déficit
    quantizado e recebe penalidade linear. No modo ``squared_slack``, a folga
    representa o excesso e a igualdade quadrática antiga é preservada.

    EN: QUBO with independent habitat slacks and an optional budget constraint.
    In the default ``linear_slack`` mode, binary slack encodes the quantized
    deficit with a linear penalty. ``squared_slack`` keeps the old quadratic
    equality. ES: en ``linear_slack`` la holgura codifica el déficit con
    penalización lineal; ``squared_slack`` conserva la igualdad cuadrática.
    """

    costs: tuple[float, ...]
    habitat_weights: tuple[tuple[int, ...], ...]
    habitat_required: tuple[int, ...]
    habitat_upper: tuple[int, ...]
    habitat_slack_slices: tuple[slice, ...]
    budget_slack_slice: slice | None
    edges: tuple[tuple[int, int], ...]
    protected_neighbors: tuple[int, ...]
    formulation_mode: str = "hard_targets_cost_connectivity"

    def summary(self) -> dict:
        result = super().summary()
        if self.params.constraint_encoding == "linear_slack":
            hard_constraints = ["original_habitat_targets", "quantized_habitat_deficits"]
            if self.params.enforce_budget:
                hard_constraints += ["original_budget", "quantized_budget_deficit"]
        else:
            hard_constraints = ["original_habitat_targets", "quantized_habitat_equalities"]
            if self.params.enforce_budget:
                hard_constraints += ["original_budget", "quantized_budget_equality"]
        result.update({
            "formulation": self.formulation_mode,
            "constraint_encoding": self.params.constraint_encoding,
            "budget_enforced": self.params.enforce_budget,
            "area_delta_ha": self.params.area_delta,
            "connectivity_edges": len(self.edges),
            "habitat_slack_variables": [s.stop - s.start for s in self.habitat_slack_slices],
            "budget_slack_variables": 0 if self.budget_slack_slice is None else self.budget_slack_slice.stop - self.budget_slack_slice.start,
            "objective": "cost_weight*cost/cost_scale-beta_e*S_E-beta_a*S_A (defaults: -lambda*K_loc)",
            "hard_constraints": hard_constraints,
        })
        return result


def _finite_positive(value, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} inválido / invalid / inválido") from exc
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"{name} deve ser positivo / must be positive / debe ser positivo")
    return result


def normalize_hard_parameters(
    inst: Instance,
    params: HardTargetParameters | None = None,
    **overrides,
) -> HardTargetParameters:
    """PT: validação também ocorre fora da CLI; nenhum peso é ignorado.

    EN: validation also occurs outside the CLI; no weight is silently ignored.
    ES: validación también fuera de la CLI; ningún peso se ignora silenciosamente.
    """
    values = (params or HardTargetParameters()).to_dict()
    unknown = set(overrides) - set(values)
    if unknown:
        raise ValueError(f"Parâmetros desconhecidos / Unknown parameters / Parámetros desconocidos: {sorted(unknown)}")
    values.update({k: v for k, v in overrides.items() if v is not None})
    delta = _finite_positive(values["delta"], "delta")
    area_delta = _finite_positive(values["area_delta"], "area_delta")
    lambda_ = float(values["lambda_"])
    cost_weight = _finite_positive(values["cost_weight"], "cost_weight")
    if not math.isfinite(lambda_) or lambda_ < 0:
        raise ValueError("lambda_ deve ser não negativo / must be non-negative / debe ser no negativo")
    if not isinstance(values["enforce_budget"], bool):
        raise ValueError("enforce_budget deve ser booleano / must be boolean / debe ser booleano")
    encoding_key = str(values["constraint_encoding"]).strip().lower()
    if encoding_key not in ENCODING_ALIASES:
        raise ValueError(
            "Codificação desconhecida / Unknown encoding / Codificación desconocida: "
            f"{values['constraint_encoding']!r}. Use linear_slack ou squared_slack."
        )
    constraint_encoding = ENCODING_ALIASES[encoding_key]
    cost_scale = sum(inst.costs) if values["cost_scale"] is None else _finite_positive(values["cost_scale"], "cost_scale")
    if cost_scale <= 0:
        raise ValueError("A soma dos custos deve ser positiva / Cost sum must be positive / La suma de costos debe ser positiva")
    denominator = len(inst.edges) + sum(inst.protected_neighbors)
    beta_default = lambda_ / denominator if denominator else 0.0
    beta_e = beta_default if values["beta_e"] is None else float(values["beta_e"])
    beta_a = beta_default if values["beta_a"] is None else float(values["beta_a"])
    if any(not math.isfinite(b) or b < 0 for b in (beta_e, beta_a)):
        raise ValueError("betas devem ser não negativos / betas must be non-negative / betas deben ser no negativos")
    # PT: essa cota faz toda solução factível superar qualquer violação inteira.
    # Ela usa os betas efetivos, inclusive quando sobrepõem a normalização por lambda.
    # EN: this dominance bound separates feasible plans from integer violations,
    # including custom connectivity coefficients. ES: incluye betas personalizados.
    reward_bound = beta_e * len(inst.edges) + beta_a * sum(inst.protected_neighbors)
    dominance = cost_weight * sum(inst.costs) / cost_scale + reward_bound + 1.0
    ph = dominance if values["ph"] is None else _finite_positive(values["ph"], "ph")
    pb = dominance if values["pb"] is None else _finite_positive(values["pb"], "pb")
    return HardTargetParameters(
        delta=delta, area_delta=area_delta, lambda_=lambda_, cost_weight=cost_weight,
        cost_scale=float(cost_scale), ph=float(ph), pb=float(pb), beta_e=float(beta_e),
        beta_a=float(beta_a), enforce_budget=values["enforce_budget"],
        constraint_encoding=constraint_encoding,
    )


def _slack_bit_count(maximum: int) -> int:
    """PT/EN/ES: menor número de bits capaz de representar [0, maximum]."""
    return max(1, maximum.bit_length())


def _decode(bits: Sequence[int], section: slice) -> int:
    """PT/EN/ES: decodifica uma folga binária little-endian."""
    return sum((2 ** k) * bits[section.start + k] for k in range(section.stop - section.start))


def build_hard_target_qubo(
    inst: Instance,
    params: HardTargetParameters | None = None,
    **overrides,
) -> HardTargetQUBOModel:
    """PT: constrói min custo−conectividade com quatro metas duras.

    A restrição original é ``A_h+sum_i a_ih*x_i>=T_h``. Com ``R_h=T_h-A_h``,
    usamos ``w_ih=floor(a_ih/area_delta)`` e ``Rint_h=ceil(R_h/area_delta)``.
    A desigualdade quantizada conservadora é ``sum_i w_ih*x_i>=Rint_h``.

    No modo padrão ``linear_slack``, cada folga inteira não negativa ``d_h``
    satisfaz ``sum_i w_ih*x_i+d_h>=Rint_h`` e entra no Hamiltonian como
    ``P_H,h*d_h``. Como a penalidade é positiva, o mínimo ocorre em
    ``d_h=max(0,Rint_h-sum_i w_ih*x_i)``. Isso remove os acoplamentos
    quadráticos densos entre células do mesmo habitat.

    No modo ``squared_slack``, preserva-se a formulação anterior:
    ``s_h=sum_i w_ih*x_i-Rint_h>=0`` e ``g_h=sum_i w_ih*x_i-Rint_h-s_h=0``.
    O orçamento antigo só entra quando ``enforce_budget=True``.

    EN: minimize normalized cost minus local connectivity, subject to hard
    habitat constraints. Conservative area quantization preserves original
    feasibility. The default linear-slack encoding penalizes the quantized
    deficit directly and avoids dense same-habitat quadratic couplers.
    ES: minimiza costo normalizado menos conectividad local, con metas duras.
    La codificación lineal penaliza el déficit cuantizado y evita acopladores
    densos entre celdas del mismo hábitat.
    """
    p = normalize_hard_parameters(inst, params, **overrides)
    residuals = [t - a for t, a in zip(inst.targets, inst.protected_areas)]
    if any(r <= 0 or not math.isfinite(r) for r in residuals):
        raise ValueError("Toda meta precisa de R_h>0 / Every target needs R_h>0 / Cada meta necesita R_h>0")
    eps = 1e-12
    habitat_weights = tuple(
        tuple(max(0, math.floor(inst.areas[i][h] / p.area_delta + eps)) for i in range(inst.n))
        for h in range(inst.h)
    )
    required = tuple(max(0, math.ceil(r / p.area_delta - eps)) for r in residuals)
    if p.constraint_encoding == "linear_slack":
        # PT: a folga representa o déficit máximo, quando nenhuma célula é selecionada.
        # EN: slack represents the maximum deficit, when no cell is selected.
        # ES: la holgura representa el déficit máximo, sin celdas seleccionadas.
        upper = required
    else:
        upper = tuple(sum(weights) - target for weights, target in zip(habitat_weights, required))
    if any(value < 0 for value in upper):
        raise ValueError("Metas impossíveis mesmo selecionando tudo / Targets impossible even selecting all cells / Metas imposibles incluso seleccionando todo")

    names = [f"x{i}" for i in range(inst.n)]
    habitat_slices = []
    for h, maximum in enumerate(upper):
        count = _slack_bit_count(maximum)
        start = len(names)
        names.extend(f"s{h}_{k}" for k in range(count))
        habitat_slices.append(slice(start, len(names)))
    weights = [max(0, math.ceil(c / p.delta - eps)) for c in inst.costs]
    integer_budget = max(0, math.floor(inst.budget / p.delta + eps))
    budget_slice = None
    if p.enforce_budget:
        count = _slack_bit_count(integer_budget)
        start = len(names)
        names.extend(f"b{k}" for k in range(count))
        budget_slice = slice(start, len(names))

    qubo = {}
    offset = 0.0
    for i, cost in enumerate(inst.costs):
        _add(qubo, i, i, p.cost_weight * cost / p.cost_scale)
    for i, j in inst.edges:
        _add(qubo, i, j, -p.beta_e)
    for i, count in enumerate(inst.protected_neighbors):
        _add(qubo, i, i, -p.beta_a * count)

    if p.constraint_encoding == "linear_slack":
        # PT: penalidade linear da folga; sem termos x_i*x_j das restrições.
        # EN: linear slack penalty; no same-habitat x_i*x_j constraint terms.
        # ES: penalización lineal de la holgura; sin términos x_i*x_j.
        for h, section in enumerate(habitat_slices):
            for k in range(section.stop - section.start):
                _add(qubo, section.start + k, section.start + k, p.ph * (2 ** k))
        if p.enforce_budget:
            for k in range(budget_slice.stop - budget_slice.start):
                _add(qubo, budget_slice.start + k, budget_slice.start + k, p.pb * (2 ** k))
    else:
        def add_square(coefficients: dict[int, int], constant: int, penalty: float) -> None:
            """PT/EN/ES: adiciona penalty*(linear+constant)^2 ao QUBO."""
            nonlocal offset
            offset += penalty * constant * constant
            items = sorted(coefficients.items())
            for position, (i, value) in enumerate(items):
                _add(qubo, i, i, penalty * (value * value + 2 * constant * value))
                for j, other in items[position + 1:]:
                    _add(qubo, i, j, 2 * penalty * value * other)

        for h in range(inst.h):
            # PT: g=sum(w*x)-R-s; s usa coeficientes negativos. O sinal global do
            # quadrado é irrelevante, mas a expansão permanece transparente.
            coefficients = {i: weight for i, weight in enumerate(habitat_weights[h]) if weight}
            for k in range(habitat_slices[h].stop - habitat_slices[h].start):
                coefficients[habitat_slices[h].start + k] = -(2 ** k)
            add_square(coefficients, -required[h], p.ph)
        if p.enforce_budget:
            coefficients = {i: weight for i, weight in enumerate(weights) if weight}
            for k in range(budget_slice.stop - budget_slice.start):
                coefficients[budget_slice.start + k] = 2 ** k
            add_square(coefficients, -integer_budget, p.pb)

    b = [[inst.areas[i][h] / residuals[h] for h in range(inst.h)] for i in range(inst.n)]
    return HardTargetQUBOModel(
        qubo=qubo, offset=float(offset), names=tuple(names), weights=weights,
        integer_budget=integer_budget, residuals=residuals, b=b, params=p,
        instance_name=inst.name, tier=inst.tier, costs=inst.costs, habitat_weights=habitat_weights,
        habitat_required=required, habitat_upper=upper,
        habitat_slack_slices=tuple(habitat_slices), budget_slack_slice=budget_slice,
        edges=inst.edges, protected_neighbors=inst.protected_neighbors,
    )


def repair_hard_target_slack(model: HardTargetQUBOModel, sample: dict) -> dict | None:
    """PT: repara somente folgas; nunca altera as células ``x``.

    No modo linear, a folga ótima é o déficit quantizado; no modo quadrático,
    é o excesso quantizado. EN: repair slack variables only; never alter solver-
    selected cells ``x``. ES: repara solo holguras; nunca altera las celdas ``x``.
    """
    bits = bits_from_sample(sample, model.names)
    x = bits[:model.n]
    repaired = bits[:]
    linear = model.params.constraint_encoding == "linear_slack"
    for h, section in enumerate(model.habitat_slack_slices):
        coverage = sum(w * bit for w, bit in zip(model.habitat_weights[h], x))
        if linear:
            required = max(0, model.habitat_required[h] - coverage)
            maximum = (1 << (section.stop - section.start)) - 1
            if required > maximum:
                return None
            excess = required
        else:
            excess = coverage - model.habitat_required[h]
            if excess < 0 or excess > model.habitat_upper[h]:
                return None
        for k in range(section.stop - section.start):
            repaired[section.start + k] = (excess >> k) & 1
    if model.params.enforce_budget:
        used = sum(w * bit for w, bit in zip(model.weights, x))
        section = model.budget_slack_slice
        maximum = (1 << (section.stop - section.start)) - 1
        if linear:
            required = max(0, used - model.integer_budget)
        else:
            required = model.integer_budget - used
        if required < 0 or required > maximum:
            return None
        for k in range(section.stop - section.start):
            repaired[section.start + k] = (required >> k) & 1
    return {
        "sample": dict(zip(model.names, repaired)), "energy": qubo_energy(model, repaired),
        "changed": repaired != bits,
    }


def hard_target_energy(inst: Instance, model: HardTargetQUBOModel, bits: Sequence[int]) -> float:
    """PT/EN/ES: Hamiltonian direto da formulação corrigida."""
    p = model.params
    x = bits[:inst.n]
    objective = p.cost_weight * sum(c * bit for c, bit in zip(inst.costs, x)) / p.cost_scale
    objective -= p.beta_e * sum(x[i] * x[j] for i, j in inst.edges)
    objective -= p.beta_a * sum(count * x[i] for i, count in enumerate(inst.protected_neighbors))
    value = objective
    linear = p.constraint_encoding == "linear_slack"
    for h, section in enumerate(model.habitat_slack_slices):
        slack = _decode(bits, section)
        if linear:
            # PT: a energia é a do par (x,d); para x fixo, minimizar d recai
            # exatamente no déficit. EN: this is the pair energy; minimizing d
            # for fixed x gives the deficit. ES: minimizar d da el déficit.
            value += p.ph * slack
        else:
            residual = sum(w * bit for w, bit in zip(model.habitat_weights[h], x)) - model.habitat_required[h] - slack
            value += p.ph * residual * residual
    if p.enforce_budget:
        section = model.budget_slack_slice
        slack = _decode(bits, section)
        if linear:
            value += p.pb * slack
        else:
            residual = sum(w * bit for w, bit in zip(model.weights, x)) + slack - model.integer_budget
            value += p.pb * residual * residual
    return float(value)


def evaluate_hard_target_sample(
    inst: Instance,
    model: HardTargetQUBOModel,
    sample: dict,
    energy: float | None = None,
) -> dict:
    """PT: separa metas originais, déficits quantizados e orçamento opcional."""
    bits = bits_from_sample(sample, model.names)
    x = bits[:inst.n]
    cost = sum(c * bit for c, bit in zip(inst.costs, x))
    totals = [a + sum(inst.areas[i][h] * x[i] for i in range(inst.n)) for h, a in enumerate(inst.protected_areas)]
    targets_met = [total + 1e-7 * max(1.0, target) >= target for total, target in zip(totals, inst.targets)]
    p = model.params
    linear = p.constraint_encoding == "linear_slack"
    habitat_residuals = []
    habitat_shortfalls = []
    habitat_slack_values = []
    for h, section in enumerate(model.habitat_slack_slices):
        coverage = sum(w * bit for w, bit in zip(model.habitat_weights[h], x))
        slack = _decode(bits, section)
        habitat_slack_values.append(int(slack))
        if linear:
            shortfall = max(0, model.habitat_required[h] - coverage)
            habitat_shortfalls.append(int(shortfall))
            # PT: zero significa folga ótima; positivo representa folga redundante.
            # EN: zero means optimal slack; positive values encode redundant slack.
            # ES: cero significa holgura óptima; positivos indican holgura redundante.
            habitat_residuals.append(int(slack - shortfall))
        else:
            residual = coverage - model.habitat_required[h] - slack
            habitat_shortfalls.append(int(max(0, -residual)))
            habitat_residuals.append(int(residual))
    if p.enforce_budget:
        section = model.budget_slack_slice
        slack = _decode(bits, section)
        budget_slack = int(slack)
        used_budget = sum(w * bit for w, bit in zip(model.weights, x))
        if linear:
            overage = max(0, used_budget - model.integer_budget)
            # PT: ``integer_residual`` continua sendo a infração de orçamento; a
            # folga ótima é igual a essa infração no modo linear.
            budget_residual = int(overage)
            budget_exact = bool(slack == overage)
        else:
            budget_residual = int(used_budget + slack - model.integer_budget)
            budget_slack = int(slack)
            budget_exact = bool(budget_residual == 0)
    else:
        budget_slack = 0
        budget_residual = 0
        budget_exact = True
    denominator = len(inst.edges) + sum(inst.protected_neighbors)
    se = sum(x[i] * x[j] for i, j in inst.edges)
    sa = sum(count * x[i] for i, count in enumerate(inst.protected_neighbors))
    connectivity = (se + sa) / denominator if denominator else 0.0
    cost_term = p.cost_weight * cost / p.cost_scale
    # PT: com os padrões, isto é custo_normalizado-lambda*K_loc. Se beta_E ou
    # beta_A forem personalizados, o objetivo auditado segue exatamente o QUBO.
    # EN/ES: custom connectivity coefficients are audited exactly as in the QUBO.
    objective = cost_term - p.beta_e * se - p.beta_a * sa
    quantized_habitats_exact = bool(all(r == 0 for r in habitat_residuals))
    result = {
        "sample": dict(zip(model.names, bits)), "cells": inst.plan_to_cells(x),
        "cost": float(cost), "budget": inst.budget,
        "budget_feasible": bool(cost <= inst.budget + 1e-8),
        "budget_enforced": p.enforce_budget,
        "budget_slack_value": int(budget_slack),
        "integer_residual": int(budget_residual),
        "quantized_exact": bool(budget_exact),
        "energy_qubo": qubo_energy(model, bits),
        "energy_hamiltonian": hard_target_energy(inst, model, bits),
        "energy_cancellation_scale": float(abs(model.offset)),
        "total_protected_areas": totals,
        "habitat_deficits_ha": [max(0.0, target - total) for target, total in zip(inst.targets, totals)],
        "habitat_targets_met": sum(targets_met),
        "all_habitat_targets_met": bool(all(targets_met)),
        "quantized_habitat_shortfalls": habitat_shortfalls,
        "quantized_habitat_slack_values": habitat_slack_values,
        "quantized_habitat_residuals": habitat_residuals,
        "quantized_habitats_exact": quantized_habitats_exact,
        "selected_adjacencies": int(se), "protected_contacts": int(sa),
        "connectivity": float(connectivity), "cost_objective": float(cost_term),
        "objective_cost_connectivity": float(objective),
        "objective_without_budget": float(objective),
        "constraint_encoding": p.constraint_encoding,
    }
    if energy is not None:
        result["energy_reported"] = float(energy)
        result["energy_difference"] = float(energy) - result["energy_qubo"]
    return result
