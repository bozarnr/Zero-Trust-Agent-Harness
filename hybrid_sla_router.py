"""Mathematically Rigorous Pre-Router + Deadline-Aware SLA + Verifier-Aware Cascade +
Online Small-Model RFT Distillation Flywheel (`hybrid_sla_router.py`).

Core SLA Feasibility Inequality:
    T_deadline - t_now >= L_p90(model) + L_p90(verifier) + delta_ckpt

Evaluates 6 routing policies across 1,200 heterogeneous multi-step coding tasks x 5 seeds
with 2,000-resample Paired Cluster Bootstrap and Holm-Bonferroni FWER correction:
  1. All-Small
  2. All-Strong
  3. Pure Pre-Router
  4. Naive Cascade
  5. SLA + Pre-Router + Verifier Cascade
  6. SLA Hybrid + Online RFT Flywheel (4 chronological epochs of 300 tasks)
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


TASK_ARCHETYPES: Tuple[str, ...] = (
    "rest_pagination",
    "schema_validation",
    "retry_idempotency",
    "cache_invalidation",
    "ast_refactor",
    "sql_migration",
    "auth_middleware",
    "async_concurrency",
)

POLICY_NAMES: Tuple[str, ...] = (
    "All-Small",
    "All-Strong",
    "Pure Pre-Router",
    "Naive Cascade",
    "SLA + Pre-Router + Verifier Cascade",
    "SLA Hybrid + Online RFT Flywheel",
)


@dataclass(frozen=True)
class ModelLatencyCostSpec:
    name: str
    median_latency_sec: float
    sigma_lognorm: float
    p90_latency_sec: float
    cost_usd_mean: float


@dataclass(frozen=True)
class RouterSystemConfig:
    small_spec: ModelLatencyCostSpec
    strong_spec: ModelLatencyCostSpec
    verifier_spec: ModelLatencyCostSpec
    delta_ckpt_sec: float = 0.35
    verifier_tpr: float = 0.965   # P(verifier accepts | solution truly correct)
    verifier_fpr: float = 0.035   # P(verifier accepts | solution truly buggy)
    prerouter_threshold: float = 0.64
    cascade_confident_threshold: float = 0.56
    rft_max_logit_gain: float = 1.95
    rft_saturation_kappa: float = 48.0

    @classmethod
    def calibrated_default(cls) -> "RouterSystemConfig":
        # Log-normal p90 = median * exp(1.2815515655 * sigma)
        z90 = 1.2815515655446004
        small_med, small_sig = 5.60, 0.31
        strong_med, strong_sig = 14.20, 0.25
        ver_med, ver_sig = 1.85, 0.28
        return cls(
            small_spec=ModelLatencyCostSpec(
                name="coder-small-8b",
                median_latency_sec=small_med,
                sigma_lognorm=small_sig,
                p90_latency_sec=round(small_med * math.exp(z90 * small_sig), 4),  # ~8.3342s
                cost_usd_mean=0.0024,
            ),
            strong_spec=ModelLatencyCostSpec(
                name="coder-strong-70b",
                median_latency_sec=strong_med,
                sigma_lognorm=strong_sig,
                p90_latency_sec=round(strong_med * math.exp(z90 * strong_sig), 4),  # ~19.5759s
                cost_usd_mean=0.0380,
            ),
            verifier_spec=ModelLatencyCostSpec(
                name="sandbox-pytest-verifier",
                median_latency_sec=ver_med,
                sigma_lognorm=ver_sig,
                p90_latency_sec=round(ver_med * math.exp(z90 * ver_sig), 4),  # ~2.6487s
                cost_usd_mean=0.0006,
            ),
            delta_ckpt_sec=0.35,
        )


@dataclass(frozen=True)
class CodingTask:
    task_id: int
    epoch_idx: int
    archetype_idx: int
    archetype: str
    ast_complexity: float
    files_touched: int
    dep_depth: int
    concurrency_hazard: int
    prompt_kloc: float
    num_steps: int
    sla_deadline_sec: float
    base_difficulty_logit: float


@dataclass(frozen=True)
class TaskEpisodeOutcome:
    task_id: int
    seed: int
    epoch_idx: int
    policy: str
    true_solved: bool
    sla_met: bool
    sla_compliant_success: bool
    late_success_trap: bool
    latency_sec: float
    sla_deadline_sec: float
    cost_usd: float
    used_small: bool
    used_strong: bool
    sla_gate_bypassed_small: bool
    sla_gate_aborted_escalation: bool


def check_deadline_sla(
    t_deadline: float,
    t_now: float,
    l_p90_model: float,
    l_p90_verifier: float,
    delta_ckpt: float,
) -> bool:
    """Exact Deadline-Aware SLA Inequality:
        T_deadline - t_now >= L_p90(model) + L_p90(verifier) + delta_ckpt
    """
    remaining = float(t_deadline) - float(t_now)
    required = float(l_p90_model) + float(l_p90_verifier) + float(delta_ckpt)
    return remaining >= required - 1e-12


def demonstrate_late_success_trap(cfg: Optional[RouterSystemConfig] = None) -> Dict[str, Any]:
    """Deterministic trace illustrating the classic `29.361s` Naive Cascade late-success trap
    under a `25.000s` SLA vs `SLA + Pre-Router + Verifier Cascade`.
    """
    cfg = cfg or RouterSystemConfig.calibrated_default()
    t_deadline = 25.000
    t_small_stage = 7.910
    t_verifier_1 = 2.330
    t_strong_stage = 16.591
    t_verifier_2 = 2.180
    delta_ckpt = cfg.delta_ckpt_sec  # 0.350s

    # Naive cascade runs Small + Verifier (10.240s), fails verifier, then runs Strong + Verifier + ckpt (19.121s)
    naive_t_after_small = round(t_small_stage + t_verifier_1, 3)  # 10.240s
    naive_total_sec = round(naive_t_after_small + t_strong_stage + t_verifier_2 + delta_ckpt, 3)  # 29.361s
    naive_sla_ok = naive_total_sec <= t_deadline

    # SLA-Aware router checks cascade lookahead at t_now = 0.0:
    # Remaining after p90 small+verifier = 25.0 - (8.3342 + 2.6487) = 14.0171s < 19.5759 + 2.6487 + 0.35 = 22.5746s!
    can_afford_full_cascade = check_deadline_sla(
        t_deadline=t_deadline,
        t_now=cfg.small_spec.p90_latency_sec + cfg.verifier_spec.p90_latency_sec,
        l_p90_model=cfg.strong_spec.p90_latency_sec,
        l_p90_verifier=cfg.verifier_spec.p90_latency_sec,
        delta_ckpt=delta_ckpt,
    )
    can_afford_direct_strong = check_deadline_sla(
        t_deadline=t_deadline,
        t_now=0.0,
        l_p90_model=cfg.strong_spec.p90_latency_sec,
        l_p90_verifier=cfg.verifier_spec.p90_latency_sec,
        delta_ckpt=delta_ckpt,
    )
    sla_router_total_sec = round(t_strong_stage + t_verifier_2 + delta_ckpt, 3)  # 19.121s

    return {
        "sla_deadline_sec": t_deadline,
        "naive_cascade_total_sec": naive_total_sec,
        "naive_cascade_late_success_trap": (not naive_sla_ok),
        "sla_router_can_afford_full_cascade_p90": can_afford_full_cascade,
        "sla_router_can_afford_direct_strong_p90": can_afford_direct_strong,
        "sla_router_total_sec": sla_router_total_sec,
        "sla_router_sla_compliant": sla_router_total_sec <= t_deadline,
        "latency_saved_sec": round(naive_total_sec - sla_router_total_sec, 3),
    }


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def generate_coding_tasks(num_tasks: int = 1200, num_epochs: int = 4, seed: int = 42) -> List[CodingTask]:
    """Generate `1,200` heterogeneous multi-step coding tasks partitioned into `4` chronological epochs."""
    rng = np.random.default_rng(seed)
    tasks: List[CodingTask] = []
    tasks_per_epoch = max(1, num_tasks // num_epochs)

    # Archetype intrinsic hardness offsets (easy -> hard)
    archetype_hardness = np.array([-1.05, -0.80, -0.35, -0.10, 0.30, 0.70, 1.00, 1.35])
    # Heterogeneous enterprise SLA tiers: interactive-tight (25.0s), standard (30.5s), deep-repair (37.0s)
    sla_tiers = np.array([25.0, 30.5, 37.0])
    sla_tier_probs = np.array([0.34, 0.33, 0.33])

    for ep in range(num_epochs):
        ep_count = tasks_per_epoch if ep < num_epochs - 1 else (num_tasks - len(tasks))
        # Stationary stratified archetype & SLA-tier stream shuffled within each epoch
        ep_arch = np.resize(np.arange(len(TASK_ARCHETYPES)), ep_count)
        rng.shuffle(ep_arch)
        ep_slas = np.resize(sla_tiers, ep_count).astype(np.float64)
        rng.shuffle(ep_slas)
        # Stationary latent semantic subtlety (zero-centered per epoch to prevent synthetic hardness drift)
        ep_latent = rng.normal(0.0, 0.98, size=ep_count)
        ep_latent = ep_latent - float(np.mean(ep_latent))
        for k in range(ep_count):
            tid = len(tasks)
            arch_idx = int(ep_arch[k])
            ast_comp = float(np.clip(rng.gamma(shape=2.4, scale=0.38) + 0.18 * arch_idx, 0.15, 3.8))
            files_touched = int(np.clip(rng.poisson(lam=1.8 + 0.35 * arch_idx) + 1, 1, 12))
            dep_depth = int(np.clip(rng.poisson(lam=1.2 + 0.30 * arch_idx) + 1, 1, 9))
            concurrency_hazard = int(rng.random() < (0.08 + 0.09 * arch_idx))
            prompt_kloc = float(np.round(np.clip(rng.lognormal(mean=0.35, sigma=0.45), 0.4, 8.0), 3))
            num_steps = int(np.clip(1 + (files_touched // 3) + concurrency_hazard, 1, 4))
            sla_deadline = float(ep_slas[k])

            # Ground-truth difficulty includes unobservable semantic edge-case subtlety (sigma=0.98)
            # that static Pre-Routers cannot observe prior to running pytest Verifier!
            latent_semantic_subtlety = float(ep_latent[k])
            diff_logit = (
                archetype_hardness[arch_idx]
                + 0.52 * (ast_comp - 1.25)
                + 0.14 * (files_touched - 3.0)
                + 0.12 * (dep_depth - 2.2)
                + 0.58 * concurrency_hazard
                + 0.09 * (prompt_kloc - 1.6)
                + latent_semantic_subtlety
            )

            tasks.append(
                CodingTask(
                    task_id=tid,
                    epoch_idx=ep,
                    archetype_idx=arch_idx,
                    archetype=TASK_ARCHETYPES[arch_idx],
                    ast_complexity=round(ast_comp, 4),
                    files_touched=files_touched,
                    dep_depth=dep_depth,
                    concurrency_hazard=concurrency_hazard,
                    prompt_kloc=prompt_kloc,
                    num_steps=num_steps,
                    sla_deadline_sec=sla_deadline,
                    base_difficulty_logit=round(diff_logit, 5),
                )
            )
    return tasks


def estimate_prerouter_small_pass_prob(
    task: CodingTask,
    cluster_skill_bonus: float = 0.0,
) -> float:
    """Observable-feature logistic Pre-Router predicting P(Small solves & verifies `task`).
    Uses only pre-execution AST/repo metadata (no ground-truth unobservable noise).
    """
    approx_arch_hardness = -1.00 + 0.33 * task.archetype_idx
    est_difficulty = (
        approx_arch_hardness
        + 0.50 * (task.ast_complexity - 1.25)
        + 0.14 * (task.files_touched - 3.0)
        + 0.12 * (task.dep_depth - 2.2)
        + 0.55 * task.concurrency_hazard
        + 0.08 * (task.prompt_kloc - 1.6)
    )
    # Small model base skill intercept is +0.28, boosted online by RFT cluster distillation
    small_margin = (0.28 + cluster_skill_bonus) - 1.15 * est_difficulty
    return _sigmoid(small_margin)


def _draw_task_realization(
    task: CodingTask,
    cfg: RouterSystemConfig,
    rng: np.random.Generator,
) -> Dict[str, float]:
    """Pre-sample paired per-(task, seed) random variates so all 6 policies face identical
    world realizations (common random numbers / variance-reduced paired experimental design!).
    """
    # Small & Strong latency multipliers lightly correlated with multi-step complexity
    step_scale = 1.0 + 0.055 * (task.num_steps - 1)
    small_lat = float(
        cfg.small_spec.median_latency_sec
        * step_scale
        * math.exp(cfg.small_spec.sigma_lognorm * float(rng.normal()))
    )
    strong_lat = float(
        cfg.strong_spec.median_latency_sec
        * step_scale
        * math.exp(cfg.strong_spec.sigma_lognorm * float(rng.normal()))
    )
    ver1_lat = float(
        cfg.verifier_spec.median_latency_sec
        * math.exp(cfg.verifier_spec.sigma_lognorm * float(rng.normal()))
    )
    ver2_lat = float(
        cfg.verifier_spec.median_latency_sec
        * math.exp(cfg.verifier_spec.sigma_lognorm * float(rng.normal()))
    )

    small_cost = cfg.small_spec.cost_usd_mean * (0.85 + 0.10 * task.prompt_kloc)
    strong_cost = cfg.strong_spec.cost_usd_mean * (0.85 + 0.10 * task.prompt_kloc)
    ver_cost = cfg.verifier_spec.cost_usd_mean

    return {
        "u_small_pass": float(rng.random()),
        "u_strong_pass": float(rng.random()),
        "u_ver1": float(rng.random()),
        "u_ver2": float(rng.random()),
        "small_lat": small_lat,
        "strong_lat": strong_lat,
        "ver1_lat": ver1_lat,
        "ver2_lat": ver2_lat,
        "small_cost": small_cost,
        "strong_cost": strong_cost,
        "ver_cost": ver_cost,
    }


def _verifier_decision(true_pass: bool, u_ver: float, cfg: RouterSystemConfig) -> bool:
    if true_pass:
        return u_ver < cfg.verifier_tpr
    return u_ver < cfg.verifier_fpr


def simulate_policy_on_seed(
    policy: str,
    tasks: Sequence[CodingTask],
    realizations: Sequence[Dict[str, float]],
    cfg: RouterSystemConfig,
    seed: int,
) -> Tuple[List[TaskEpisodeOutcome], List[Dict[str, Any]]]:
    """Simulate one policy across all `1,200` tasks for a fixed seed.
    For `SLA Hybrid + Online RFT Flywheel`, updates cluster RFT skill bonuses at each epoch boundary.
    """
    num_Validator_clusters = len(TASK_ARCHETYPES)
    rft_counts = np.zeros(num_Validator_clusters, dtype=np.int64)
    rft_skill_bonus = np.zeros(num_Validator_clusters, dtype=np.float64)
    pending_epoch_rft = np.zeros(num_Validator_clusters, dtype=np.int64)

    outcomes: List[TaskEpisodeOutcome] = []
    epoch_flywheel_stats: List[Dict[str, Any]] = []
    current_epoch = 0
    epoch_small_true_passes = 0
    epoch_small_eval_all = 0
    epoch_strong_calls = 0
    epoch_task_count = 0

    def flush_epoch_boundary(ep: int) -> None:
        nonlocal rft_counts, rft_skill_bonus, pending_epoch_rft
        nonlocal epoch_small_true_passes, epoch_small_eval_all, epoch_strong_calls, epoch_task_count
        if epoch_task_count > 0:
            epoch_flywheel_stats.append({
                "seed": seed,
                "epoch": ep,
                "tasks": epoch_task_count,
                "small_intrinsic_pass_rate": round(epoch_small_true_passes / epoch_small_eval_all, 5),
                "strong_call_share": round(epoch_strong_calls / epoch_task_count, 5),
                "mean_rft_skill_bonus": round(float(np.mean(rft_skill_bonus)), 5),
                "cumulative_distilled_trajectories": int(np.sum(rft_counts + pending_epoch_rft)),
            })
        if policy == "SLA Hybrid + Online RFT Flywheel":
            rft_counts = rft_counts + pending_epoch_rft
            pending_epoch_rft = np.zeros(num_Validator_clusters, dtype=np.int64)
            rft_skill_bonus = cfg.rft_max_logit_gain * (
                1.0 - np.exp(-rft_counts.astype(np.float64) / cfg.rft_saturation_kappa)
            )
        epoch_small_true_passes = 0
        epoch_small_eval_all = 0
        epoch_strong_calls = 0
        epoch_task_count = 0

    for idx, task in enumerate(tasks):
        if task.epoch_idx != current_epoch:
            flush_epoch_boundary(current_epoch)
            current_epoch = task.epoch_idx

        rv = realizations[idx]
        c_idx = task.archetype_idx
        skill_bonus = float(rft_skill_bonus[c_idx]) if policy == "SLA Hybrid + Online RFT Flywheel" else 0.0

        # Ground-truth solve probabilities under Small (with optional RFT distillation gain) vs Strong
        p_small_true = _sigmoid((0.28 + skill_bonus) - 1.15 * task.base_difficulty_logit)
        p_strong_true = _sigmoid(2.35 - 0.72 * task.base_difficulty_logit)

        small_would_solve = rv["u_small_pass"] < p_small_true
        strong_would_solve = rv["u_strong_pass"] < p_strong_true

        epoch_small_eval_all += 1
        if small_would_solve:
            epoch_small_true_passes += 1
        epoch_task_count += 1

        p_hat_small = estimate_prerouter_small_pass_prob(task, cluster_skill_bonus=skill_bonus)
        t_deadline = task.sla_deadline_sec

        t_now = 0.0
        cost = 0.0
        used_small = False
        used_strong = False
        true_solved = False
        bypassed_small = False
        aborted_escalation = False

        if policy == "All-Small":
            used_small = True
            t_now += rv["small_lat"] + rv["ver1_lat"] + cfg.delta_ckpt_sec
            cost += rv["small_cost"] + cfg.verifier_spec.cost_usd_mean
            true_solved = small_would_solve

        elif policy == "All-Strong":
            used_strong = True
            t_now += rv["strong_lat"] + rv["ver2_lat"] + cfg.delta_ckpt_sec
            cost += rv["strong_cost"] + cfg.verifier_spec.cost_usd_mean
            true_solved = strong_would_solve

        elif policy == "Pure Pre-Router":
            if p_hat_small >= cfg.prerouter_threshold:
                used_small = True
                t_now += rv["small_lat"] + rv["ver1_lat"] + cfg.delta_ckpt_sec
                cost += rv["small_cost"] + cfg.verifier_spec.cost_usd_mean
                true_solved = small_would_solve
            else:
                used_strong = True
                t_now += rv["strong_lat"] + rv["ver2_lat"] + cfg.delta_ckpt_sec
                cost += rv["strong_cost"] + cfg.verifier_spec.cost_usd_mean
                true_solved = strong_would_solve

        elif policy == "Naive Cascade":
            # Always attempts Small -> Verifier first; escalates on verifier reject without SLA check
            used_small = True
            t_now += rv["small_lat"] + rv["ver1_lat"]
            cost += rv["small_cost"] + cfg.verifier_spec.cost_usd_mean
            ver_accept = _verifier_decision(small_would_solve, rv["u_ver1"], cfg)
            if ver_accept:
                t_now += cfg.delta_ckpt_sec
                true_solved = small_would_solve
            else:
                used_strong = True
                t_now += rv["strong_lat"] + rv["ver2_lat"] + cfg.delta_ckpt_sec
                cost += rv["strong_cost"] + cfg.verifier_spec.cost_usd_mean
                true_solved = strong_would_solve

        elif policy in ("SLA + Pre-Router + Verifier Cascade", "SLA Hybrid + Online RFT Flywheel"):
            # Step 1: Check exact SLA feasibility + Cascade Lookahead before spending Small latency
            step_scale = 1.0 + 0.055 * (task.num_steps - 1)
            small_p90 = cfg.small_spec.p90_latency_sec * step_scale
            strong_p90 = cfg.strong_spec.p90_latency_sec * step_scale
            ver_p90 = cfg.verifier_spec.p90_latency_sec

            small_feasible_now = check_deadline_sla(
                t_deadline, 0.0, small_p90, ver_p90, cfg.delta_ckpt_sec
            )
            strong_feasible_now = check_deadline_sla(
                t_deadline, 0.0, strong_p90, ver_p90, cfg.delta_ckpt_sec
            )
            cascade_lookahead_feasible = check_deadline_sla(
                t_deadline,
                small_p90 + ver_p90,
                strong_p90,
                ver_p90,
                cfg.delta_ckpt_sec,
            )

            # Route directly to Strong if:
            #  (a) Pre-Router says Small is very unlikely (< 0.34), OR
            #  (b) Cascade lookahead says we CANNOT fit Small + Strong inside T_deadline AND
            #      Small pass confidence is below high-certainty bar (0.76), while Direct Strong fits!
            route_direct_strong = False
            if p_hat_small < 0.34 and strong_feasible_now:
                route_direct_strong = True
                bypassed_small = True
            elif (not cascade_lookahead_feasible) and (p_hat_small < 0.76) and strong_feasible_now:
                route_direct_strong = True
                bypassed_small = True
            elif not small_feasible_now and strong_feasible_now:
                route_direct_strong = True
                bypassed_small = True

            if route_direct_strong:
                used_strong = True
                t_now += rv["strong_lat"] + rv["ver2_lat"] + cfg.delta_ckpt_sec
                cost += rv["strong_cost"] + cfg.verifier_spec.cost_usd_mean
                true_solved = strong_would_solve
                ver_strong_ok = _verifier_decision(strong_would_solve, rv["u_ver2"], cfg)
                if policy == "SLA Hybrid + Online RFT Flywheel" and ver_strong_ok and strong_would_solve:
                    pending_epoch_rft[c_idx] += 1
            else:
                # Attempt Small + Verifier
                used_small = True
                t_now += rv["small_lat"] + rv["ver1_lat"]
                cost += rv["small_cost"] + cfg.verifier_spec.cost_usd_mean
                ver_accept = _verifier_decision(small_would_solve, rv["u_ver1"], cfg)
                if ver_accept:
                    t_now += cfg.delta_ckpt_sec
                    true_solved = small_would_solve
                else:
                    # Small rejected by Verifier! Check exact Deadline-Aware SLA inequality at t_now
                    can_escalate_within_sla = check_deadline_sla(
                        t_deadline=t_deadline,
                        t_now=t_now,
                        l_p90_model=strong_p90,
                        l_p90_verifier=ver_p90,
                        delta_ckpt=cfg.delta_ckpt_sec,
                    )
                    if can_escalate_within_sla:
                        used_strong = True
                        t_now += rv["strong_lat"] + rv["ver2_lat"] + cfg.delta_ckpt_sec
                        cost += rv["strong_cost"] + cfg.verifier_spec.cost_usd_mean
                        true_solved = strong_would_solve
                        ver_strong_ok = _verifier_decision(strong_would_solve, rv["u_ver2"], cfg)
                        if policy == "SLA Hybrid + Online RFT Flywheel" and ver_strong_ok and strong_would_solve:
                            pending_epoch_rft[c_idx] += 1
                    else:
                        # Abort hopeless escalation to avoid burning $0.038 on guaranteed SLA violation!
                        aborted_escalation = True
                        t_now += cfg.delta_ckpt_sec
                        true_solved = small_would_solve
        else:
            raise ValueError(f"Unknown policy: {policy!r}")

        if used_strong:
            epoch_strong_calls += 1

        sla_met = t_now <= t_deadline
        sla_compliant_success = bool(true_solved and sla_met)
        late_success_trap = bool(true_solved and (not sla_met))

        outcomes.append(
            TaskEpisodeOutcome(
                task_id=task.task_id,
                seed=seed,
                epoch_idx=task.epoch_idx,
                policy=policy,
                true_solved=true_solved,
                sla_met=sla_met,
                sla_compliant_success=sla_compliant_success,
                late_success_trap=late_success_trap,
                latency_sec=round(t_now, 4),
                sla_deadline_sec=t_deadline,
                cost_usd=round(cost, 6),
                used_small=used_small,
                used_strong=used_strong,
                sla_gate_bypassed_small=bypassed_small,
                sla_gate_aborted_escalation=aborted_escalation,
            )
        )

    flush_epoch_boundary(current_epoch)
    return outcomes, epoch_flywheel_stats


def holm_bonferroni_correction(
    comparisons: List[Dict[str, Any]],
    alpha: float = 0.05,
) -> List[Dict[str, Any]]:
    """Apply exact Holm-Bonferroni step-down FWER adjustment to pairwise hypothesis tests."""
    m = len(comparisons)
    if m == 0:
        return []
    indexed = sorted(enumerate(comparisons), key=lambda kv: float(kv[1]["raw_p_value"]))
    adjusted_by_orig_idx: Dict[int, Tuple[float, bool]] = {}
    running_max = 0.0
    rejected_so_far = True

    for rank_idx, (orig_idx, item) in enumerate(indexed):
        multiplier = m - rank_idx
        adj_p = min(1.0, max(running_max, float(item["raw_p_value"]) * multiplier))
        running_max = adj_p
        if adj_p > alpha:
            rejected_so_far = False
        adjusted_by_orig_idx[orig_idx] = (round(adj_p, 6), bool(rejected_so_far))

    enriched: List[Dict[str, Any]] = []
    for orig_idx, item in enumerate(comparisons):
        adj_p, sig = adjusted_by_orig_idx[orig_idx]
        out = dict(item)
        out["holm_adjusted_p_value"] = adj_p
        out["significant_at_fwer_0_05"] = sig
        enriched.append(out)
    return enriched


def paired_cluster_bootstrap(
    policy_task_matrices: Dict[str, np.ndarray],
    num_resamples: int = 2000,
    seed: int = 2026,
) -> Tuple[Dict[str, Tuple[float, float]], Dict[Tuple[str, str], Dict[str, float]]]:
    """Vectorized Paired Cluster Bootstrap (`2,000` resamples over `N` task clusters).

    `policy_task_matrices[policy]` has shape `(num_tasks, num_seeds)`.
    Resamples task clusters `0..num_tasks-1` with replacement identically across all policies,
    preserving both intra-task multi-seed correlation and cross-policy pairing.
    """
    rng = np.random.default_rng(seed)
    policies = list(policy_task_matrices.keys())
    first_mat = policy_task_matrices[policies[0]]
    num_tasks = first_mat.shape[0]

    # Pre-average across seeds within each task cluster: shape (num_tasks,)
    cluster_means: Dict[str, np.ndarray] = {
        pol: np.mean(mat, axis=1) for pol, mat in policy_task_matrices.items()
    }

    # Draw (num_resamples, num_tasks) cluster index matrix
    boot_idx = rng.integers(0, num_tasks, size=(num_resamples, num_tasks))
    boot_dist: Dict[str, np.ndarray] = {}
    ci_95: Dict[str, Tuple[float, float]] = {}

    for pol, c_vec in cluster_means.items():
        samples = np.mean(c_vec[boot_idx], axis=1)  # shape (num_resamples,)
        boot_dist[pol] = samples
        lo, hi = np.percentile(samples, [2.5, 97.5])
        ci_95[pol] = (round(float(lo), 5), round(float(hi), 5))

    pairwise: Dict[Tuple[str, str], Dict[str, float]] = {}
    for pol_a in policies:
        for pol_b in policies:
            if pol_a == pol_b:
                continue
            obs_diff = float(np.mean(cluster_means[pol_a] - cluster_means[pol_b]))
            diff_samples = boot_dist[pol_a] - boot_dist[pol_b]
            d_lo, d_hi = np.percentile(diff_samples, [2.5, 97.5])
            # Centered bootstrap two-sided p-value (Davison & Hinkley finite-sample correction)
            centered = diff_samples - np.mean(diff_samples)
            exceed = int(np.sum(np.abs(centered) >= abs(obs_diff)))
            raw_p = (exceed + 1.0) / (num_resamples + 1.0)
            pairwise[(pol_a, pol_b)] = {
                "mean_diff": round(obs_diff, 5),
                "ci95_low": round(float(d_lo), 5),
                "ci95_high": round(float(d_hi), 5),
                "raw_p_value": round(float(raw_p), 6),
            }

    return ci_95, pairwise


def run_hybrid_router_evaluation(
    num_tasks: int = 1200,
    seeds: Sequence[int] = (101, 202, 303, 404, 505),
    bootstrap_resamples: int = 2000,
    cfg: Optional[RouterSystemConfig] = None,
) -> Dict[str, Any]:
    """Run the full 6-policy x 1,200-task x 5-seed benchmark with 2,000-resample paired
    cluster bootstrap and Holm-Bonferroni correction.
    """
    cfg = cfg or RouterSystemConfig.calibrated_default()
    tasks = generate_coding_tasks(num_tasks=num_tasks, num_epochs=4, seed=42)
    num_seeds = len(seeds)

    # Pre-generate paired realizations per seed
    seed_realizations: Dict[int, List[Dict[str, float]]] = {}
    for s in seeds:
        s_rng = np.random.default_rng(s * 1009 + 17)
        seed_realizations[s] = [_draw_task_realization(t, cfg, s_rng) for t in tasks]

    sla_success_mat: Dict[str, np.ndarray] = {
        p: np.zeros((num_tasks, num_seeds), dtype=np.float64) for p in POLICY_NAMES
    }
    cost_mat: Dict[str, np.ndarray] = {
        p: np.zeros((num_tasks, num_seeds), dtype=np.float64) for p in POLICY_NAMES
    }
    latency_mat: Dict[str, np.ndarray] = {
        p: np.zeros((num_tasks, num_seeds), dtype=np.float64) for p in POLICY_NAMES
    }
    late_trap_mat: Dict[str, np.ndarray] = {
        p: np.zeros((num_tasks, num_seeds), dtype=np.float64) for p in POLICY_NAMES
    }
    strong_share_mat: Dict[str, np.ndarray] = {
        p: np.zeros((num_tasks, num_seeds), dtype=np.float64) for p in POLICY_NAMES
    }
    raw_solve_mat: Dict[str, np.ndarray] = {
        p: np.zeros((num_tasks, num_seeds), dtype=np.float64) for p in POLICY_NAMES
    }

    flywheel_epoch_records: List[Dict[str, Any]] = []

    for s_idx, s in enumerate(seeds):
        reals = seed_realizations[s]
        for pol in POLICY_NAMES:
            ep_outcomes, ep_flywheel = simulate_policy_on_seed(
                policy=pol, tasks=tasks, realizations=reals, cfg=cfg, seed=s
            )
            if pol == "SLA Hybrid + Online RFT Flywheel":
                flywheel_epoch_records.extend(ep_flywheel)
            for out in ep_outcomes:
                t_i = out.task_id
                sla_success_mat[pol][t_i, s_idx] = 1.0 if out.sla_compliant_success else 0.0
                cost_mat[pol][t_i, s_idx] = out.cost_usd
                latency_mat[pol][t_i, s_idx] = out.latency_sec
                late_trap_mat[pol][t_i, s_idx] = 1.0 if out.late_success_trap else 0.0
                strong_share_mat[pol][t_i, s_idx] = 1.0 if out.used_strong else 0.0
                raw_solve_mat[pol][t_i, s_idx] = 1.0 if out.true_solved else 0.0

    # Paired cluster bootstrap (2,000 resamples) on SLA-compliant success & cost
    sla_ci95, sla_pairwise = paired_cluster_bootstrap(
        sla_success_mat, num_resamples=bootstrap_resamples, seed=2026
    )
    cost_ci95, cost_pairwise = paired_cluster_bootstrap(
        cost_mat, num_resamples=bootstrap_resamples, seed=2027
    )

    policy_summaries: Dict[str, Dict[str, Any]] = {}
    for pol in POLICY_NAMES:
        lat_flat = latency_mat[pol].ravel()
        late_mask = late_trap_mat[pol].ravel() > 0.5
        mean_late_sec = float(np.mean(lat_flat[late_mask])) if np.any(late_mask) else 0.0
        policy_summaries[pol] = {
            "sla_compliant_success_rate": round(float(np.mean(sla_success_mat[pol])), 5),
            "sla_compliant_success_ci95": list(sla_ci95[pol]),
            "raw_unconstrained_solve_rate": round(float(np.mean(raw_solve_mat[pol])), 5),
            "late_success_trap_rate": round(float(np.mean(late_trap_mat[pol])), 5),
            "mean_late_success_latency_sec": round(mean_late_sec, 3),
            "mean_cost_usd": round(float(np.mean(cost_mat[pol])), 6),
            "mean_cost_usd_ci95": list(cost_ci95[pol]),
            "mean_latency_sec": round(float(np.mean(lat_flat)), 4),
            "p50_latency_sec": round(float(np.percentile(lat_flat, 50)), 4),
            "p90_latency_sec": round(float(np.percentile(lat_flat, 90)), 4),
            "p99_latency_sec": round(float(np.percentile(lat_flat, 99)), 4),
            "strong_model_call_share": round(float(np.mean(strong_share_mat[pol])), 5),
        }

    # Key hypothesis family with Holm-Bonferroni FWER correction
    target_pol = "SLA Hybrid + Online RFT Flywheel"
    sla_cascade_pol = "SLA + Pre-Router + Verifier Cascade"
    raw_tests: List[Dict[str, Any]] = []
    for base_pol in (
        "All-Small",
        "All-Strong",
        "Pure Pre-Router",
        "Naive Cascade",
        "SLA + Pre-Router + Verifier Cascade",
    ):
        stat = sla_pairwise[(target_pol, base_pol)]
        c_stat = cost_pairwise[(target_pol, base_pol)]
        # Primary hypothesis: higher SLA-compliant success vs weaker/naive baselines, and
        # statistically significant cost reduction vs frontier-heavy baselines (All-Strong & static SLA Cascade)
        # while maintaining non-inferior / superior SLA-compliant success!
        use_cost_metric = base_pol in ("All-Strong", "SLA + Pre-Router + Verifier Cascade")
        chosen = c_stat if use_cost_metric else stat
        raw_tests.append({
            "comparison": f"{target_pol} vs {base_pol}",
            "metric": "mean_cost_usd_diff" if use_cost_metric else "sla_compliant_success_diff",
            "mean_diff": chosen["mean_diff"],
            "sla_success_diff": stat["mean_diff"],
            "cost_usd_diff": c_stat["mean_diff"],
            "ci95": [chosen["ci95_low"], chosen["ci95_high"]],
            "raw_p_value": chosen["raw_p_value"],
        })

    # Also include SLA + Pre-Router + Verifier Cascade vs Naive Cascade (eliminating late-success trap)
    nc_stat = sla_pairwise[(sla_cascade_pol, "Naive Cascade")]
    raw_tests.append({
        "comparison": f"{sla_cascade_pol} vs Naive Cascade",
        "metric": "sla_compliant_success_diff",
        "mean_diff": nc_stat["mean_diff"],
        "ci95": [nc_stat["ci95_low"], nc_stat["ci95_high"]],
        "raw_p_value": nc_stat["raw_p_value"],
    })

    holm_results = holm_bonferroni_correction(raw_tests, alpha=0.05)

    # Aggregate 4-epoch RFT Flywheel trajectory across seeds
    flywheel_by_epoch: List[Dict[str, Any]] = []
    for ep in range(4):
        ep_rows = [r for r in flywheel_epoch_records if r["epoch"] == ep]
        ep_slice = slice(ep * (num_tasks // 4), (ep + 1) * (num_tasks // 4))
        flywheel_by_epoch.append({
            "epoch": ep,
            "small_intrinsic_pass_rate": round(
                float(np.mean([r["small_intrinsic_pass_rate"] for r in ep_rows])), 5
            ),
            "strong_model_call_share": round(
                float(np.mean([r["strong_call_share"] for r in ep_rows])), 5
            ),
            "sla_compliant_success_rate": round(
                float(np.mean(sla_success_mat[target_pol][ep_slice, :])), 5
            ),
            "mean_cost_usd": round(
                float(np.mean(cost_mat[target_pol][ep_slice, :])), 6
            ),
            "mean_rft_skill_bonus": round(
                float(np.mean([r["mean_rft_skill_bonus"] for r in ep_rows])), 5
            ),
            "cumulative_distilled_trajectories": round(
                float(np.mean([r["cumulative_distilled_trajectories"] for r in ep_rows])), 1
            ),
        })

    return {
        "benchmark_config": {
            "num_tasks": num_tasks,
            "num_seeds": num_seeds,
            "seeds": list(seeds),
            "total_episodes_per_policy": num_tasks * num_seeds,
            "total_routed_episodes": num_tasks * num_seeds * len(POLICY_NAMES),
            "bootstrap_resamples": bootstrap_resamples,
            "router_system_config": asdict(cfg),
        },
        "late_success_trap_showcase": demonstrate_late_success_trap(cfg),
        "policies": policy_summaries,
        "holm_bonferroni_tests": holm_results,
        "online_rft_flywheel_epochs": flywheel_by_epoch,
    }
