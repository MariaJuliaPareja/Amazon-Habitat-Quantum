"""API pública trilíngue / Trilingual public API / API pública trilingüe."""

from .analysis import assess_plan, compare_run_to_baseline, model_from_result
from .data import Instance, available_instances, load_instance
from .formulation import (
    Parameters, QUBOModel, assert_consistent, build_qubo, evaluate_sample,
    hamiltonian_energy, qubo_energy, qubo_to_ising, repaired_slack_sample,
    summarize_samples,
)
from .hard_targets import HardTargetParameters, HardTargetQUBOModel, build_hard_target_qubo
from .resources import embedding_qubit_report, logical_qubit_report
from .solvers import refine_samples, solve_cpsat, solve_local, solve_tabu
from .runner import run_experiment

__all__ = [
    "Instance", "Parameters", "QUBOModel", "HardTargetParameters", "HardTargetQUBOModel", "assess_plan", "available_instances", "assert_consistent",
    "build_hard_target_qubo", "build_qubo", "compare_run_to_baseline", "embedding_qubit_report", "evaluate_sample", "hamiltonian_energy", "load_instance", "logical_qubit_report", "model_from_result",
    "qubo_energy", "qubo_to_ising", "refine_samples", "repaired_slack_sample",
    "run_experiment", "solve_cpsat", "solve_local", "solve_tabu", "summarize_samples",
]
__version__ = "2.2.0"
