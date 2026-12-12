"""Finite-loss check for all seventeen regularizers. No environment."""

from __future__ import annotations

import os
from pathlib import Path

os.environ["JAX_PLATFORMS"] = "cpu"

import jax
import jax.numpy as jnp
import numpy as np

from cw_sac import buffer as replay
from cw_sac.agent import OBS_BODY, _choose_head, _gaussian_logprob
from cw_sac.regularize import REGULARIZERS, mlp_hidden, make_agent


def _tree_norm(tree) -> float:
    total = 0.0
    for leaf in jax.tree.leaves(tree):
        total += float(np.sum(np.square(np.asarray(jax.device_get(leaf)))))
    return float(np.sqrt(total))


def check_trunk(num_tasks: int) -> None:
    agent = make_agent("l2", num_tasks, coef=0.0, per_task=8, stat_batch=8, stat_chunk=8)
    params, _targets, _opt = agent.init(jax.random.PRNGKey(0))
    obs = jax.random.normal(jax.random.PRNGKey(1), (4, OBS_BODY + num_tasks))
    action = jax.random.normal(jax.random.PRNGKey(2), (4, 4))
    hidden = mlp_hidden(params.actor, obs[:, :OBS_BODY])
    head = params.actor["params"]["Dense_0"]
    mu = _choose_head(hidden @ head["kernel"] + head["bias"], obs[:, OBS_BODY:], num_tasks)
    mu_net, _log_std = agent.actor.apply(params.actor, obs)
    if not np.allclose(np.asarray(mu), np.asarray(mu_net), atol=1e-5):
        raise SystemExit("actor trunk does not match Actor.apply")
    critic_in = jnp.concatenate([obs[:, :OBS_BODY], action], axis=-1)
    hidden_c = mlp_hidden(params.critic1, critic_in)
    head_c = params.critic1["params"]["Dense_0"]
    q = _choose_head(hidden_c @ head_c["kernel"] + head_c["bias"], obs[:, OBS_BODY:], num_tasks)[:, 0]
    q_net = agent.critic.apply(params.critic1, obs, action)
    if not np.allclose(np.asarray(q), np.asarray(q_net), atol=1e-5):
        raise SystemExit("critic trunk does not match Critic.apply")
    print("trunk matches the modules")


def _batch(rng, num_tasks, batch):
    rng, k1, k2, k3 = jax.random.split(rng, 4)
    obs = jax.random.normal(k1, (batch, OBS_BODY + num_tasks))
    # One-hot so the head selection is a real task.
    obs = obs.at[:, OBS_BODY:].set(0)
    obs = obs.at[:, OBS_BODY].set(1)
    return {
        "obs": obs,
        "action": jnp.tanh(jax.random.normal(k2, (batch, 4))),
        "next_obs": obs,
        "reward": jax.random.normal(k3, (batch,)),
        "done": jnp.zeros((batch,), dtype=jnp.float32),
    }


def check_one(name: str) -> None:
    num_tasks = 2
    batch_n = 8
    agent = make_agent(
        name,
        num_tasks,
        per_task=8,
        stat_batch=8,
        stat_chunk=8,
        lr=1e-3,
        gamma=0.99,
        polyak=0.995,
        target_std=0.089,
    )
    rng = jax.random.PRNGKey(0)
    rng, init_rng = jax.random.split(rng)
    params, targets, opt_state = agent.init(init_rng)
    pack = agent.initial_pack(params)
    buf = replay.empty(64, OBS_BODY + num_tasks)
    transitions = _batch(rng, num_tasks, 32)
    buf = replay.insert(
        buf,
        {
            "obs": transitions["obs"],
            "action": transitions["action"],
            "next_obs": transitions["next_obs"],
            "reward": transitions["reward"],
            "done": transitions["done"],
        },
    )
    rng, sample_rng, ref_rng, step_rng = jax.random.split(rng, 4)
    batch = replay.sample(buf, sample_rng, batch_n)
    ref = replay.sample(buf, ref_rng, batch_n)
    params, targets, opt_state, pack, metrics = agent.update(
        params, targets, opt_state, batch, step_rng, jnp.int32(0), pack, ref
    )
    for key, value in metrics.items():
        number = float(np.asarray(jax.device_get(value)))
        if not np.isfinite(number):
            raise SystemExit(f"{name} first update {key} is {number}")
    pack = agent.consolidate(params, buf, pack, jax.random.PRNGKey(3))
    if not bool(jax.device_get(pack.has_previous)):
        raise SystemExit(f"{name} consolidate did not arm the penalty")
    rng, sample_rng, ref_rng, step_rng = jax.random.split(rng, 4)
    batch = replay.sample(buf, sample_rng, batch_n)
    ref = replay.sample(buf, ref_rng, batch_n)
    _params, _targets, _opt, pack, metrics = agent.update(
        params, targets, opt_state, batch, step_rng, jnp.int32(1), pack, ref
    )
    for key, value in metrics.items():
        number = float(np.asarray(jax.device_get(value)))
        if not np.isfinite(number):
            raise SystemExit(f"{name} second update {key} is {number}")
    reg = float(np.asarray(jax.device_get(metrics["bc_loss"])))
    print(f"{name:16} reg {reg:.6f}  pi {float(np.asarray(metrics['pi_loss'])):.3f}")


def _assign(tree, keys, value):
    """Return a new parameter tree with one leaf replaced.

    ``FrozenDict.unfreeze`` shares the nested containers that Flax keeps inside
    the frozen tree, so writing into that copy also changes the original.
    """

    def one(path, leaf):
        names = tuple(getattr(part, "key", getattr(part, "name", None)) for part in path)
        if names == tuple(keys):
            return value
        return leaf

    return jax.tree.map_with_path(one, tree)


def check_formulas() -> None:
    """Catch the formula bugs that a finite loss does not catch."""
    num_tasks = 2
    agent = make_agent("l2", num_tasks, coef=1.0, per_task=4, stat_batch=4, stat_chunk=4)
    rng = jax.random.PRNGKey(0)
    params, _targets, _opt = agent.init(rng)
    pack = agent.consolidate(params, _tiny_buf(num_tasks), agent.initial_pack(params), rng, 0)
    batch = _batch(rng, num_tasks, 4)
    task = jnp.int32(1)
    base = agent.actor_penalty(params.actor, params, _targets, batch, batch, pack, rng, rng, task)
    trunk = params.actor["params"]["MLP_0"]["Dense_1"]["kernel"]
    moved_trunk = _assign(params.actor, ("params", "MLP_0", "Dense_1", "kernel"), trunk + 0.2)
    pen_trunk = agent.actor_penalty(moved_trunk, params, _targets, batch, batch, pack, rng, rng, task)
    head = params.actor["params"]["Dense_0"]["kernel"]
    cols = (jnp.arange(head.shape[1]) % num_tasks) == 1
    moved_head = _assign(params.actor, ("params", "Dense_0", "kernel"), head.at[:, cols].add(1.0))
    pen_head = agent.actor_penalty(moved_head, params, _targets, batch, batch, pack, rng, rng, task)
    if not (float(pen_trunk) > float(base) + 1.0 and abs(float(pen_head) - float(base)) < 1e-4):
        raise SystemExit(f"L2 head mask failed base {base} trunk {pen_trunk} head {pen_head}")
    pack_two = agent.consolidate(params, _tiny_buf(num_tasks), pack, rng, 1)
    pen_two = agent.actor_penalty(moved_trunk, params, _targets, batch, batch, pack_two, rng, rng, task)
    if abs(float(pen_two) - 2.0 * float(pen_trunk)) > 1e-3 * max(1.0, abs(float(pen_two))):
        raise SystemExit(f"L2 importance did not grow: one task {pen_trunk} two tasks {pen_two}")

    k_in2_out3 = jnp.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=jnp.float32)
    from cw_sac.regularize import isometry_gram, parseval_gram

    if abs(float(isometry_gram(k_in2_out3))) > 1e-5:
        raise SystemExit(f"isometry should be zero for this partial isometry, got {isometry_gram(k_in2_out3)}")
    # Flax (in, out)=(2, 3). Parseval is ||K.T @ K - I_3||_F^2 = 1.
    if abs(float(parseval_gram(k_in2_out3, 1.0)) - 1.0) > 1e-5:
        raise SystemExit(f"parseval gram {parseval_gram(k_in2_out3, 1.0)} is not ||WW^T - I||")
    from cw_sac.regularize import network_parseval

    before = float(network_parseval(params.actor, 1.0))
    after = float(network_parseval(moved_head, 1.0))
    if abs(before - after) > 1e-4:
        raise SystemExit("parseval penalizes the task head")

    kl_agent = make_agent("policy-kl", num_tasks, coef=1.0, per_task=4, stat_batch=4, stat_chunk=4)
    kl_pack = kl_agent.initial_pack(params)
    obs = batch["obs"][:1]
    mu, log_std = kl_agent.actor.apply(params.actor, obs)
    kl_pack = kl_pack._replace(
        obs=kl_pack.obs.at[:1].set(obs),
        mu=kl_pack.mu.at[:1].set(jnp.zeros_like(mu)),
        log_std=kl_pack.log_std.at[:1].set(jnp.zeros_like(log_std)),
        mem_size=jnp.int32(1),
        has_previous=jnp.bool_(True),
    )
    got = float(kl_agent.actor_penalty(params.actor, params, _targets, batch, batch, kl_pack, rng, rng, task))
    from cw_sac.distill import kl_diag_gaussian

    forward = float(kl_diag_gaussian(mu, log_std, jnp.zeros_like(mu), jnp.zeros_like(log_std)))
    reverse = float(kl_diag_gaussian(jnp.zeros_like(mu), jnp.zeros_like(log_std), mu, log_std))
    if abs(got - forward) > 1e-4 or abs(got - reverse) < 1e-3:
        raise SystemExit(f"policy KL direction got {got} forward {forward} reverse {reverse}")

    bc = make_agent("bc", num_tasks, coef=1.0, per_task=4, stat_batch=4, stat_chunk=4)
    bc_pack = bc.initial_pack(params)._replace(
        obs=kl_pack.obs,
        mu=kl_pack.mu,
        mem_size=jnp.int32(1),
        has_previous=jnp.bool_(True),
    )
    bc_pack = bc_pack._replace(log_std=bc_pack.log_std.at[:1].set(jnp.zeros_like(log_std)))
    bc_pen = float(bc.actor_penalty(params.actor, params, _targets, batch, batch, bc_pack, rng, rng, task))
    if abs(bc_pen - forward) > 1e-4:
        raise SystemExit(f"BC actor penalty {bc_pen} is not KL(current || expert) {forward}")

    fr = make_agent("feature-replay", num_tasks, coef=1.0, per_task=4, stat_batch=4, stat_chunk=4)
    action = jnp.tanh(mu)
    fr_pack = fr.initial_pack(params)._replace(
        obs=kl_pack.obs,
        action=kl_pack.action.at[:1].set(action),
        prev_action=kl_pack.prev_action.at[:1].set(action),
        feature=kl_pack.feature.at[:1].set(100.0),
        mem_size=jnp.int32(1),
        has_previous=jnp.bool_(True),
    )
    fr_pen = float(fr.actor_penalty(params.actor, params, _targets, batch, batch, fr_pack, rng, rng, task))
    fr_pack2 = fr_pack._replace(feature=jnp.zeros_like(fr_pack.feature))
    fr_pen2 = float(fr.actor_penalty(params.actor, params, _targets, batch, batch, fr_pack2, rng, rng, task))
    if abs(fr_pen - fr_pen2) > 1e-5:
        raise SystemExit("feature replay still depends on stored features")

    ewc = make_agent("ewc", num_tasks, coef=1.0, per_task=4, stat_batch=4, stat_chunk=4)
    ewc_pack = ewc.initial_pack(params)
    ones = jax.tree.map(jnp.ones_like, params.actor)
    zeros = jax.tree.map(jnp.zeros_like, params.actor)
    anchor0 = params.actor
    anchor1 = moved_trunk
    ewc_pack = ewc_pack._replace(
        ewc_anchor=jax.tree.map(lambda a, b: jnp.stack([a, b]), anchor0, anchor1),
        ewc_fisher=jax.tree.map(lambda a, b: jnp.stack([a, b]), ones, zeros),
        task_count=jnp.int32(2),
        has_previous=jnp.bool_(True),
    )
    # At the second anchor the first task still contributes, so the penalty is not zero.
    at_second = float(ewc.actor_penalty(anchor1, params, _targets, batch, batch, ewc_pack, rng, rng, task))
    if at_second < 1.0:
        raise SystemExit(f"EWC collapsed to a single anchor, penalty at the latest anchor is {at_second}")

    one_obs = jnp.repeat(batch["obs"][:1], 4, axis=0)
    fisher_a, _c1, _c2 = ewc._estimate(params, one_obs, jnp.zeros((4, 4)))
    fisher_b, _c1, _c2 = ewc._estimate(params, one_obs, jnp.full((4, 4), 0.9))
    if _tree_norm(jax.tree.map(lambda a, b: a - b, fisher_a, fisher_b)) > 1e-6:
        raise SystemExit("EWC Fisher depends on the replay action")
    mu1, log_std1 = ewc.actor.apply(params.actor, batch["obs"][:1])
    draws = mu1 + jnp.exp(log_std1) * jax.random.normal(jax.random.PRNGKey(11), (4096, 4))

    def score_sq(raw):
        def logp(actor):
            m, ls = ewc.actor.apply(actor, batch["obs"][:1])
            return _gaussian_logprob(raw[None], m, ls)[0]

        return jax.tree.map(jnp.square, jax.grad(logp)(params.actor))

    sampled = jax.tree.map(lambda leaf: jnp.mean(leaf, axis=0), jax.lax.map(score_sq, draws, batch_size=256))
    exact_sum = sum(float(jnp.sum(leaf)) for leaf in jax.tree.leaves(fisher_a))
    sampled_sum = sum(float(jnp.sum(leaf)) for leaf in jax.tree.leaves(sampled))
    if abs(exact_sum - sampled_sum) > 0.15 * max(exact_sum, 1e-6):
        raise SystemExit(f"EWC Fisher {exact_sum} does not match sampled scores {sampled_sum}")

    si = make_agent("si", num_tasks, coef=1.0, per_task=4, stat_batch=4, stat_chunk=4, si_xi=0.1)
    si_pack = si.initial_pack(params)
    start = jax.tree.map(lambda leaf: leaf - 1.0, params.actor)
    omega = jax.tree.map(jnp.ones_like, params.actor)
    si_pack = si_pack._replace(
        si_actor=omega,
        si_start_actor=start,
        si_critic1=jax.tree.map(jnp.ones_like, params.critic1),
        si_start_critic1=jax.tree.map(lambda leaf: leaf - 1.0, params.critic1),
        si_critic2=jax.tree.map(jnp.ones_like, params.critic2),
        si_start_critic2=jax.tree.map(lambda leaf: leaf - 1.0, params.critic2),
        imp_actor=jax.tree.map(jnp.zeros_like, params.actor),
        imp_critic1=jax.tree.map(jnp.zeros_like, params.critic1),
        imp_critic2=jax.tree.map(jnp.zeros_like, params.critic2),
    )
    folded = si._fold_si(params, si_pack)
    got_imp = float(jax.tree.leaves(folded.imp_actor)[0].reshape(-1)[0])
    if abs(got_imp - (1.0 / 1.1)) > 1e-4:
        raise SystemExit(f"SI importance {got_imp} is not ω/(Δ^2+ξ) = {1/1.1}")
    negative = si._fold_si(
        params, si_pack._replace(si_actor=jax.tree.map(lambda leaf: -jnp.ones_like(leaf), params.actor))
    )
    got_neg = float(jax.tree.leaves(negative.imp_actor)[0].reshape(-1)[0])
    if abs(got_neg - (-1.0 / 1.1)) > 1e-4:
        raise SystemExit(f"SI dropped a negative path integral: {got_neg}")
    for free in ("l2", "si"):
        if make_agent(free, num_tasks, per_task=4, stat_batch=4, stat_chunk=4).regularize_critic:
            raise SystemExit(f"{free} regularizes the critic by default")

    vcl = make_agent("vcl", num_tasks, coef=1.0, per_task=4, stat_batch=4, stat_chunk=4)
    vcl_pack = vcl.initial_pack(params)._replace(
        has_previous=jnp.bool_(True),
        vcl_prior_mean=params.actor,
        vcl_prior_logvar=vcl.initial_pack(params).vcl_logvar,
    )
    # prior logvar above is the initial posterior logvar, and prior mean is the current mean.
    vcl_pack = vcl_pack._replace(vcl_logvar=vcl_pack.vcl_prior_logvar)
    kl = float(vcl._kl(params.actor, vcl_pack.vcl_logvar, vcl_pack))
    if abs(kl) > 1e-3:
        raise SystemExit(f"VCL KL at the previous posterior is {kl}")

    wd = make_agent("weight-decay", num_tasks, coef=0.1, per_task=4, stat_batch=4, stat_chunk=4, lr=1.0)
    from cw_sac.regularize import decay_kernels

    decayed = decay_kernels(params, wd.lr * wd.coef)
    k0 = params.actor["params"]["MLP_0"]["Dense_1"]["kernel"]
    k1 = decayed.actor["params"]["MLP_0"]["Dense_1"]["kernel"]
    b0 = params.actor["params"]["MLP_0"]["Dense_1"]["bias"]
    b1 = decayed.actor["params"]["MLP_0"]["Dense_1"]["bias"]
    if not np.allclose(np.asarray(k1), np.asarray(k0) * 0.9, atol=1e-5):
        raise SystemExit("AdamW did not scale kernels by (1 - ηλ)")
    if not np.allclose(np.asarray(b0), np.asarray(b1)):
        raise SystemExit("AdamW decayed a bias")
    scale = params.actor["params"]["MLP_0"]["LayerNorm_0"]["scale"]
    scale_d = decayed.actor["params"]["MLP_0"]["LayerNorm_0"]["scale"]
    if not np.allclose(np.asarray(scale), np.asarray(scale_d)):
        raise SystemExit("AdamW decayed LayerNorm")

    from cw_sac.regularize import network_isometry, sample_train_and_ref

    iso_before = float(network_isometry(params.actor))
    iso_after = float(network_isometry(moved_head))
    if abs(iso_before - iso_after) < 1e-4:
        raise SystemExit("dynamical isometry ignores the task head")
    iso_grad = jax.grad(network_isometry)(params.actor)
    iso_norm = _tree_norm(iso_grad)
    parseval_grad = _tree_norm(jax.grad(lambda actor: network_parseval(actor, 1.0))(params.actor))
    print(
        f"parseval at init {before:.4f}  parseval grad {parseval_grad:.4f}"
        f"  isometry grad {iso_norm:.4f}  iso step {iso_norm * 1e-3 * 1e-3:.6e}"
    )

    buf = replay.empty(20, OBS_BODY + num_tasks)
    rows = _batch(jax.random.PRNGKey(9), num_tasks, 20)
    rows["obs"] = jnp.arange(20, dtype=jnp.float32)[:, None] * jnp.ones((1, OBS_BODY + num_tasks))
    buf = replay.insert(buf, rows)
    train, ref = sample_train_and_ref(buf, jax.random.PRNGKey(1), 4, disjoint=True)
    train_ids = set(np.asarray(train["obs"][:, 0]).tolist())
    ref_ids = set(np.asarray(ref["obs"][:, 0]).tolist())
    if len(train_ids) != 4 or len(ref_ids) != 4 or train_ids & ref_ids:
        raise SystemExit(f"train and reference batches overlap: {sorted(train_ids)} {sorted(ref_ids)}")
    jit_train, jit_ref = jax.jit(lambda b, k: sample_train_and_ref(b, k, 4, disjoint=True))(
        buf, jax.random.PRNGKey(2)
    )
    jit_train_ids = set(np.asarray(jit_train["obs"][:, 0]).tolist())
    jit_ref_ids = set(np.asarray(jit_ref["obs"][:, 0]).tolist())
    if len(jit_train_ids) != 4 or jit_train_ids & jit_ref_ids:
        raise SystemExit("jitted reference batch is not disjoint")

    lane = make_agent(
        "feature-replay", num_tasks, coef=1.0, per_task=8, stat_batch=4, stat_chunk=4, num_envs=4
    )
    ring = replay.empty(32, OBS_BODY + num_tasks)
    actions = jnp.arange(40, dtype=jnp.float32)[:, None] * jnp.ones((1, 4))
    payload = _batch(jax.random.PRNGKey(5), num_tasks, 40)
    payload["action"] = actions
    payload["done"] = jnp.zeros((40,), dtype=jnp.float32)
    ring = replay.insert(ring, payload)
    stored = lane._store_jump_memory(params, ring, lane.initial_pack(params), jax.random.PRNGKey(6))
    got_prev = np.asarray(stored.prev_action[:8, 0])
    got_action = np.asarray(stored.action[:8, 0])

    def _ring_value(physical: int) -> float:
        # 40 writes into 32 slots. Indices 0..7 hold the wrapped values 32..39.
        return float(32 + physical) if physical < 8 else float(physical)

    for action_v, prev_v in zip(got_action, got_prev):
        physical = int(action_v) % 32
        expect = _ring_value((physical - 4) % 32)
        if abs(prev_v - expect) > 1e-4:
            raise SystemExit(f"feature replay pair {action_v} -> {prev_v}, expected {expect}")

    pc = make_agent("policy-churn", num_tasks, per_task=4, stat_batch=4, stat_chunk=4)
    pc_pack = pc.initial_pack(params)
    at_rest = float(pc.actor_penalty(params.actor, params, _targets, batch, batch, pc_pack, rng, rng, task))
    if abs(at_rest) > 1e-12:
        raise SystemExit(f"policy churn is {at_rest} when the network has not moved")
    mu_bias = params.actor["params"]["Dense_0"]["bias"]
    shifted = _assign(params.actor, ("params", "Dense_0", "bias"), mu_bias + 0.5)
    moved = float(pc.actor_penalty(shifted, params, _targets, batch, batch, pc_pack, rng, rng, task))
    mu_now, ls_now = pc.actor.apply(shifted, batch["obs"])
    mu_before, ls_before = pc.actor.apply(params.actor, batch["obs"])
    from cw_sac.distill import kl_diag_gaussian as _kl_churn

    expect = float(pc.coef) * float(_kl_churn(mu_now, ls_now, mu_before, ls_before))
    if abs(moved - expect) > 1e-4 * max(1.0, abs(expect)):
        raise SystemExit(f"policy churn {moved} is not beta KL(current || previous) = {expect}")
    from cw_sac.agent import Critics as _Critics

    vch = make_agent("value-churn", num_tasks, coef=1.0, per_task=4, stat_batch=4, stat_chunk=4)
    q_bias = params.critic1["params"]["Dense_0"]["bias"]
    shifted_q = _assign(params.critic1, ("params", "Dense_0", "bias"), q_bias + 2.0)
    vch_pack = vch.initial_pack(params)
    vch_pen = float(
        vch.critic_penalty(
            _Critics(shifted_q, params.critic2), params, _targets, batch, batch, vch_pack, rng, rng, task
        )
    )
    q_now = vch.critic.apply(shifted_q, batch["obs"], batch["action"])
    q_before = vch.critic.apply(params.critic1, batch["obs"], batch["action"])
    expect_q = 0.5 * float(jnp.mean(jnp.square(q_now - q_before)))
    if abs(vch_pen - expect_q) > 1e-4:
        raise SystemExit(f"value churn {vch_pen} is not 1/2 mean (dQ)^2 = {expect_q}")
    after_step = vch.update(
        params, _targets, vch.reset_optimizer(params), batch, rng, task, vch_pack, batch
    )
    kept = after_step[3].prev_critic1["params"]["Dense_0"]["bias"]
    if not np.allclose(np.asarray(kept), np.asarray(q_bias)):
        raise SystemExit("churn did not keep the pre-step network as its target")

    vc = make_agent("value-clone", num_tasks, coef=1.0, per_task=4, stat_batch=4, stat_chunk=4)
    vc_pack = vc.initial_pack(params)
    remembered = vc._soft_value(params, batch["obs"], rng)
    vc_pack = vc_pack._replace(
        obs=vc_pack.obs.at[:4].set(batch["obs"]),
        value=vc_pack.value.at[:4].set(remembered),
        mem_size=jnp.int32(4),
        has_previous=jnp.bool_(True),
    )
    from cw_sac.agent import Critics

    same = float(
        vc.critic_penalty(
            Critics(params.critic1, params.critic2),
            params,
            _targets,
            batch,
            batch,
            vc_pack,
            jax.random.PRNGKey(1),
            jax.random.PRNGKey(2),
            task,
        )
    )
    other = float(
        vc.critic_penalty(
            Critics(params.critic1, params.critic2),
            params,
            _targets,
            batch,
            batch,
            vc_pack,
            jax.random.PRNGKey(3),
            jax.random.PRNGKey(4),
            task,
        )
    )
    if abs(same) > 1e-4 or abs(same - other) > 1e-5:
        raise SystemExit(f"value clone is noisy at the stored network: {same} vs {other}")

    print("formula checks passed")


def _tiny_buf(num_tasks: int):
    buf = replay.empty(32, OBS_BODY + num_tasks)
    return replay.insert(buf, _batch(jax.random.PRNGKey(4), num_tasks, 16))


def check_shuffle() -> None:
    """Sum is kept, order changes, and a fixed shift does not keep the same penalty."""
    from cw_sac.regularize import shuffle_actor_importance, shuffle_tree, weighted_sq

    value = {"w": jnp.array([0.1, 1.0], dtype=jnp.float32)}
    anchor = {"w": jnp.zeros((2,), dtype=jnp.float32)}
    weight = {"w": jnp.array([100.0, 1.0], dtype=jnp.float32)}
    swapped = {"w": jnp.array([1.0, 100.0], dtype=jnp.float32)}
    before = 0.5 * float(weighted_sq(value, anchor, weight))
    after = 0.5 * float(weighted_sq(value, anchor, swapped))
    if abs(before - 1.0) > 1e-4 or abs(after - 50.005) > 1e-3:
        raise SystemExit(f"fixed shifts 0.1 and 1.0: before {before}, after {after}")

    source = {"a": jnp.arange(8.0), "b": jnp.array([3.0, 1.0, 4.0, 1.0, 5.0])}
    got = shuffle_tree(source, jax.random.PRNGKey(1000))
    for key in source:
        left = np.asarray(source[key])
        right = np.asarray(got[key])
        if not np.isclose(left.sum(), right.sum()) or np.array_equal(left, right):
            raise SystemExit(f"shuffle of {key} did not keep the sum or did not change the order")

    num_tasks = 2
    si = make_agent("si", num_tasks, coef=1.0, per_task=4, stat_batch=4, stat_chunk=4)
    params, _targets, _opt = si.init(jax.random.PRNGKey(0))
    pack = si.initial_pack(params)

    def _fill(tree):
        leaves, treedef = jax.tree.flatten(tree)
        filled = []
        cursor = 0
        for leaf in leaves:
            values = jnp.arange(leaf.size, dtype=jnp.float32).reshape(leaf.shape) + cursor
            filled.append(values)
            cursor += int(leaf.size)
        return jax.tree.unflatten(treedef, filled)

    pack = pack._replace(imp_actor=_fill(pack.imp_actor), imp_critic1=_fill(pack.imp_critic1))
    critic_before = np.asarray(jax.tree.leaves(jax.device_get(pack.imp_critic1))[0])
    anchor_before = np.asarray(jax.tree.leaves(jax.device_get(pack.anchor_actor))[0])
    shuffled = shuffle_actor_importance(pack, jax.random.PRNGKey(1000), "si")
    actor_before = np.asarray(jax.tree.leaves(jax.device_get(pack.imp_actor))[0]).reshape(-1)
    actor_after = np.asarray(jax.tree.leaves(jax.device_get(shuffled.imp_actor))[0]).reshape(-1)
    if not np.isclose(actor_before.sum(), actor_after.sum()) or np.array_equal(actor_before, actor_after):
        raise SystemExit("SI importance shuffle did not keep the sum or the order")
    critic_after = np.asarray(jax.tree.leaves(jax.device_get(shuffled.imp_critic1))[0])
    anchor_after = np.asarray(jax.tree.leaves(jax.device_get(shuffled.anchor_actor))[0])
    if not np.array_equal(critic_before, critic_after) or not np.array_equal(anchor_before, anchor_after):
        raise SystemExit("SI shuffle moved the critic importance or the anchor")

    ewc = make_agent("ewc", num_tasks, coef=1.0, per_task=4, stat_batch=4, stat_chunk=4)
    ewc_pack = ewc.initial_pack(params)._replace(ewc_fisher=_fill(ewc.initial_pack(params).ewc_fisher))
    fisher_before = np.asarray(jax.tree.leaves(jax.device_get(ewc_pack.ewc_fisher))[0])
    ewc_after = shuffle_actor_importance(ewc_pack, jax.random.PRNGKey(1002), "ewc")
    fisher_after = np.asarray(jax.tree.leaves(jax.device_get(ewc_after.ewc_fisher))[0])
    if fisher_before.shape[0] < 2:
        raise SystemExit("EWC Fisher has no task axis")
    if not np.isclose(fisher_before[0].sum(), fisher_after[0].sum()) or np.array_equal(fisher_before[0], fisher_after[0]):
        raise SystemExit("EWC task-0 Fisher shuffle did not keep the sum or the order")
    if not np.array_equal(fisher_before[1], fisher_after[1]):
        raise SystemExit("EWC shuffle touched a task other than the first")
    numpy_pack = ewc_pack._replace(
        ewc_fisher=jax.tree.map(lambda leaf: np.array(jax.device_get(leaf)), ewc_pack.ewc_fisher)
    )
    numpy_after = shuffle_actor_importance(numpy_pack, jax.random.PRNGKey(1002), "ewc")
    numpy_fisher = np.asarray(jax.tree.leaves(jax.device_get(numpy_after.ewc_fisher))[0])
    if not np.isclose(fisher_before[0].sum(), numpy_fisher[0].sum()) or np.array_equal(fisher_before[0], numpy_fisher[0]):
        raise SystemExit("loaded NumPy Fisher did not shuffle task 0")
    if not np.array_equal(fisher_before[1], numpy_fisher[1]):
        raise SystemExit("loaded NumPy Fisher shuffle touched a later task")
    print(
        f"shuffle keeps the sum; fixed shifts give {before:.3f} then {after:.3f}"
    )


def _assert_flat(before, after, label: str) -> None:
    before_np = np.asarray(jax.device_get(before), dtype=np.float64)
    after_np = np.asarray(jax.device_get(after), dtype=np.float64)
    if before_np.shape != after_np.shape:
        raise SystemExit(f"{label} changed shape")
    if not np.isclose(before_np.sum(), after_np.sum(), rtol=1e-5, atol=1e-4):
        raise SystemExit(f"{label} sum {before_np.sum()} -> {after_np.sum()}")
    mean = before_np.mean() if before_np.size else 0.0
    if before_np.size and not np.allclose(after_np, mean, rtol=1e-5, atol=1e-5):
        raise SystemExit(f"{label} is not its mean")


def check_flatten() -> None:
    """Per-tensor mean keeps the sum and leaves the anchor and the critic alone."""
    from cw_sac.regularize import flatten_actor_importance

    weight = {"w": jnp.array([100.0, 1.0], dtype=jnp.float32), "b": jnp.array([4.0, 0.0, 2.0])}
    flat = jax.tree.map(lambda leaf: jnp.full(leaf.shape, jnp.mean(leaf)), weight)
    for key in weight:
        _assert_flat(weight[key], flat[key], key)

    num_tasks = 2
    si = make_agent("si", num_tasks, coef=1.0, per_task=4, stat_batch=4, stat_chunk=4)
    params, _targets, _opt = si.init(jax.random.PRNGKey(0))
    pack = si.initial_pack(params)

    def _fill(tree):
        leaves, treedef = jax.tree.flatten(tree)
        filled = []
        cursor = 0
        for leaf in leaves:
            values = jnp.arange(leaf.size, dtype=jnp.float32).reshape(leaf.shape) + cursor
            filled.append(values)
            cursor += int(leaf.size)
        return jax.tree.unflatten(treedef, filled)

    pack = pack._replace(imp_actor=_fill(pack.imp_actor), imp_critic1=_fill(pack.imp_critic1))
    critic_before = np.asarray(jax.tree.leaves(jax.device_get(pack.imp_critic1))[0])
    anchor_before = np.asarray(jax.tree.leaves(jax.device_get(pack.anchor_actor))[0])
    flattened = flatten_actor_importance(pack, "si")
    for before, after in zip(jax.tree.leaves(pack.imp_actor), jax.tree.leaves(flattened.imp_actor)):
        _assert_flat(before, after, "synthetic actor importance")
    critic_after = np.asarray(jax.tree.leaves(jax.device_get(flattened.imp_critic1))[0])
    anchor_after = np.asarray(jax.tree.leaves(jax.device_get(flattened.anchor_actor))[0])
    if not np.array_equal(critic_before, critic_after) or not np.array_equal(anchor_before, anchor_after):
        raise SystemExit("flatten moved the critic importance or the anchor")

    ewc = make_agent("ewc", num_tasks, coef=1.0, per_task=4, stat_batch=4, stat_chunk=4)
    ewc_pack = ewc.initial_pack(params)._replace(ewc_fisher=_fill(ewc.initial_pack(params).ewc_fisher))
    fisher_before = jax.tree.leaves(ewc_pack.ewc_fisher)[0]
    ewc_flat = flatten_actor_importance(ewc_pack, "ewc")
    fisher_after = jax.tree.leaves(ewc_flat.ewc_fisher)[0]
    _assert_flat(fisher_before[0], fisher_after[0], "EWC task-0 Fisher")
    if not np.array_equal(np.asarray(jax.device_get(fisher_before[1])), np.asarray(jax.device_get(fisher_after[1]))):
        raise SystemExit("EWC flatten touched a task other than the first")

    root = Path("/media/xiso/Storage1/xiso/mtcworld_sac/runs")
    from flax.serialization import from_bytes

    full = make_agent("si", num_tasks, coef=0.01, per_task=1024, num_envs=128)
    full_params, _full_targets, _full_opt = full.init(jax.random.PRNGKey(0))
    template = full.initial_pack(full_params)
    for seed in (0, 1, 2):
        path = root / f"cw10_penalty_si_seed{seed}_task0" / "reg_task_0.msgpack"
        if not path.is_file():
            raise SystemExit(f"missing snapshot {path}")
        loaded = from_bytes(template, path.read_bytes())
        before_sum = float(sum(np.sum(np.asarray(jax.device_get(leaf))) for leaf in jax.tree.leaves(loaded.imp_actor)))
        anchor_leaf = np.asarray(jax.tree.leaves(jax.device_get(loaded.anchor_actor))[0])
        critic_leaf = np.asarray(jax.tree.leaves(jax.device_get(loaded.imp_critic1))[0])
        got = flatten_actor_importance(loaded, "si")
        after_sum = float(sum(np.sum(np.asarray(jax.device_get(leaf))) for leaf in jax.tree.leaves(got.imp_actor)))
        print(f"si seed {seed} importance sum {before_sum:.6f} -> {after_sum:.6f}")
        if not np.isclose(before_sum, after_sum, rtol=1e-5, atol=1e-3):
            raise SystemExit(f"si seed {seed} sum changed")
        for leaf in jax.tree.leaves(got.imp_actor):
            values = np.asarray(jax.device_get(leaf), dtype=np.float64)
            if values.size and not np.allclose(values, values.mean(), rtol=1e-5, atol=1e-5):
                raise SystemExit(f"si seed {seed} tensor is not constant")
        if not np.array_equal(anchor_leaf, np.asarray(jax.tree.leaves(jax.device_get(got.anchor_actor))[0])):
            raise SystemExit(f"si seed {seed} anchor moved")
        if not np.array_equal(critic_leaf, np.asarray(jax.tree.leaves(jax.device_get(got.imp_critic1))[0])):
            raise SystemExit(f"si seed {seed} critic importance moved")
    print("flatten keeps the sum; anchor and critic stay")


def check_diag() -> None:
    """The logged penalty term is the term inside the actor loss, coef included once."""
    from cw_sac.regularize import ACTOR_DIAG_KEYS

    num_tasks = 2
    agent = make_agent("ewc", num_tasks, coef=10000.0, per_task=4, stat_batch=4, stat_chunk=4)
    agent.records_diag = True
    rng = jax.random.PRNGKey(1)
    params, targets, opt_state = agent.init(rng)
    pack = agent.consolidate(params, _tiny_buf(num_tasks), agent.initial_pack(params), rng, 0)
    kernel = params.actor["params"]["MLP_0"]["Dense_0"]["kernel"]
    moved = _assign(params.actor, ("params", "MLP_0", "Dense_0", "kernel"), kernel + 0.05)
    params = params._replace(actor=moved)
    batch = _batch(rng, num_tasks, 4)
    metrics = agent.update(params, targets, opt_state, batch, rng, jnp.int32(1), pack, batch)[4]
    for key in ACTOR_DIAG_KEYS:
        number = float(np.asarray(jax.device_get(metrics[key])))
        if not np.isfinite(number):
            raise SystemExit(f"diag {key} is {number}")
    reg_term = float(np.asarray(jax.device_get(metrics["reg_term"])))
    bc_loss = float(np.asarray(jax.device_get(metrics["bc_loss"])))
    if abs(reg_term - bc_loss) > 1e-4:
        raise SystemExit(f"reg_term {reg_term} is not the actor penalty {bc_loss}")
    if float(np.asarray(jax.device_get(metrics["reg_grad_norm"]))) <= 0.0:
        raise SystemExit("penalty gradient norm did not move off the anchor")
    if reg_term <= 0.0:
        raise SystemExit("penalty term did not move off the anchor")
    print(f"diag finite  reg_term {reg_term:.6f}")


def main() -> None:
    check_shuffle()
    check_flatten()
    check_diag()
    check_trunk(2)
    if tuple(REGULARIZERS) != tuple(REGULARIZERS.keys()):
        raise SystemExit("registry is not a stable mapping")
    if len(REGULARIZERS) != 17:
        raise SystemExit(f"expected 17 regularizers, found {len(REGULARIZERS)}")
    check_formulas()
    for name in REGULARIZERS:
        check_one(name)
    print("all 17 regularizers finite")


if __name__ == "__main__":
    main()
