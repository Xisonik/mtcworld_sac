"""WAVE on the continual-learning SAC used by the rest of this repo.

Each task owns a sparse set of hidden neurons. The pattern comes from a
self-organizing map on a description of the task: 19 of 64 map units, tiled
onto the 256-wide layers. Neurons used by a finished task stay frozen.
Weights that a new task shares with those frozen neurons are multiplied by
a per-layer beta, so old knowledge is reused without being rewritten.
Critics, temperature and Adam are reinitialized with the task. The replay
buffer is cleared too.

The reference network is 1024 units wide. Here the same SOM sparsity sits
on this repo's 256-wide actor. The map is trained on MiniLM embeddings of
the task hints (all-MiniLM-L12-v2). LayerNorm, the mean bias and the
pre-tanh log std are stored once per task and selected by the task id, so
an old mask keeps the noise and the scale it was trained with.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import NamedTuple
from urllib.request import urlretrieve

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import linen as nn

from cw_sac.agent import (
    ACTION_DIM,
    LOG_STD_MAX,
    LOG_STD_MIN,
    OBS_BODY,
    Critics,
    Params,
    SAC,
    Targets,
    _GLOROT,
    _gaussian_logprob,
    _squash,
)
from cw_sac.distill import obs_with_task

WIDTH = 256
SOM_SIDE = 8
SOM_TOPK = 19
N_LAYERS = 4

HINTS = {
    "hammer": "Hammer a screw on the wall.",
    "push-wall": "Bypass a wall and push a puck to a goal.",
    "faucet-close": "Rotate the faucet clockwise.",
    "push-back": "Pull a puck to a goal.",
    "stick-pull": "Grasp a stick and pull a box with the stick.",
    "handle-press-side": "Press a handle down sideways.",
    "push": "Push the puck to a goal.",
    "shelf-place": "Pick and place a puck onto a shelf.",
    "window-close": "Push and close a window.",
    "peg-unplug-side": "Unplug a peg sideways.",
    "faucet-open": "Rotate the faucet counter-clockwise.",
    "sweep": "Sweep a puck off the table.",
    "assembly": "Pick up a nut and place it onto a peg.",
    "lever-pull": "Pull a lever down 90 degrees.",
    "dial-turn": "Rotate a dial 180 degrees.",
    "stick-push": "Grasp a stick and push a box using the stick.",
    "coffee-button": "Push a button on the coffee machine.",
    "handle-pull-side": "Pull a handle up sideways.",
    "basketball": "Dunk the basketball into the basket.",
    "sweep-into": "Sweep a puck into a hole.",
    "disassemble": "Pick a nut out of a peg.",
    "coffee-push": "Push a mug under a coffee machine.",
    "plate-slide": "Slide a plate into a cabinet.",
    "plate-slide-side": "Slide a plate into a cabinet sideways.",
    "button-press-wall": "Bypass a wall and press a button.",
    "handle-press": "Press a handle down.",
    "handle-pull": "Pull a handle up.",
    "soccer": "Kick a soccer into the goal.",
    "plate-slide-back-side": "Get a plate from the cabinet sideways.",
    "plate-slide-back": "Get a plate from the cabinet.",
    "drawer-close": "Push and close a drawer.",
    "button-press-topdown": "Press a button from the top.",
    "reach": "Reach a goal position.",
    "button-press-topdown-wall": "Bypass a wall and press a button from the top.",
    "reach-wall": "Bypass a wall and reach a goal.",
    "peg-insert-side": "Insert a peg sideways.",
    "pick-out-of-hole": "Pick up a puck from a hole.",
    "pick-place-wall": "Pick a puck, bypass a wall and place the puck.",
    "button-press": "Press a button.",
    "pick-place": "Pick and place a puck to a goal.",
    "coffee-pull": "Pull a mug from a coffee machine.",
    "window-open": "Push and open a window.",
    "door-open": "Open a door with a revolving joint.",
    "door-close": "Close a door with a revolving joint.",
    "drawer-open": "Open a drawer.",
    "hand-insert": "Insert the gripper into a hole.",
    "box-close": "Grasp the cover and close the box with it.",
    "door-lock": "Lock the door by rotating the lock clockwise.",
    "door-unlock": "Unlock the door by rotating the lock counter-clockwise.",
    "bin-picking": "Grasp the puck from one bin and place it into another bin.",
}


class WavePack(NamedTuple):
    neuron_mask: jax.Array
    beta: jax.Array
    ov_k0: jax.Array
    ov_b0: jax.Array
    ov_k1: jax.Array
    ov_b1: jax.Array
    ov_k2: jax.Array
    ov_b2: jax.Array
    ov_k3: jax.Array
    ov_b3: jax.Array
    ov_mu: jax.Array
    param_k0: jax.Array
    param_b0: jax.Array
    param_k1: jax.Array
    param_b1: jax.Array
    param_k2: jax.Array
    param_b2: jax.Array
    param_k3: jax.Array
    param_b3: jax.Array
    param_mu: jax.Array


class ActorCarry(NamedTuple):
    params: dict
    pack: WavePack


def hint_for(task_name: str) -> str:
    key = task_name.split("-v")[0]
    if key not in HINTS:
        raise KeyError(f"no WAVE description for {task_name}")
    return HINTS[key]


_MINILM_REPO = "https://huggingface.co/sentence-transformers/all-MiniLM-L12-v2/resolve/main"
_MINILM_DIM = 384


def _minilm_files() -> tuple[Path, Path]:
    root = Path.home() / ".cache" / "mtcworld_minilm"
    model = root / "model.onnx"
    tokenizer = root / "tokenizer.json"
    if model.exists() and tokenizer.exists():
        return model, tokenizer
    root.mkdir(parents=True, exist_ok=True)
    urlretrieve(f"{_MINILM_REPO}/onnx/model.onnx", model)
    urlretrieve(f"{_MINILM_REPO}/tokenizer.json", tokenizer)
    return model, tokenizer


def _encode_minilm(texts: list[str]) -> np.ndarray:
    """Mean-pooled, L2-normalized embeddings of all-MiniLM-L12-v2."""
    import onnxruntime as ort
    from tokenizers import Tokenizer

    model, tokenizer_path = _minilm_files()
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.enable_truncation(max_length=128)
    tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
    encoded = tokenizer.encode_batch(texts)
    ids = np.asarray([item.ids for item in encoded], dtype=np.int64)
    mask = np.asarray([item.attention_mask for item in encoded], dtype=np.int64)
    types = np.zeros_like(ids)
    session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    token_emb = session.run(
        None,
        {"input_ids": ids, "attention_mask": mask, "token_type_ids": types},
    )[0]
    weights = mask.astype(np.float32)[:, :, None]
    pooled = (token_emb * weights).sum(axis=1) / np.maximum(weights.sum(axis=1), 1e-9)
    pooled /= np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-9)
    return pooled.astype(np.float32)


def _minilm_vectors(texts: list[str]) -> list[np.ndarray]:
    """Embeddings for these hints. New sentences are encoded once and cached."""
    cache = Path(__file__).with_name("wave_minilm.npz")
    stored: dict[str, np.ndarray] = {}
    if cache.exists():
        data = np.load(cache)
        for text, vec in zip(data["text"], data["vec"]):
            stored[str(text)] = np.asarray(vec, dtype=np.float32)
    missing = [text for text in dict.fromkeys(texts) if text not in stored]
    if missing:
        fresh = _encode_minilm(missing)
        for text, vec in zip(missing, fresh):
            stored[text] = vec
        keys = list(stored)
        np.savez(cache, text=np.asarray(keys), vec=np.stack([stored[key] for key in keys]))
    return [stored[text] for text in texts]


def _train_som(data: np.ndarray, seed: int, iters: int = 100) -> np.ndarray:
    units = SOM_SIDE * SOM_SIDE
    rng = np.random.default_rng(seed)
    weights = rng.standard_normal((units, data.shape[1])).astype(np.float32)
    coords = np.stack(np.divmod(np.arange(units), SOM_SIDE), axis=1).astype(np.float32)
    for step in range(iters):
        sample = data[step % len(data)]
        winner = int(np.argmin(((weights - sample) ** 2).sum(axis=1)))
        sigma = 2.0 * np.exp(-step / iters)
        rate = 0.5 * np.exp(-step / iters)
        dist = ((coords - coords[winner]) ** 2).sum(axis=1)
        neigh = np.exp(-dist / (2.0 * sigma ** 2)).astype(np.float32)
        weights += rate * neigh[:, None] * (sample - weights)
    return weights


def _som_mask(weights: np.ndarray, embedding: np.ndarray) -> np.ndarray:
    units = weights.shape[0]
    order = np.argsort(((weights - embedding) ** 2).sum(axis=1))
    mask = np.zeros(units, dtype=np.float32)
    mask[order[:SOM_TOPK]] = 1.0
    reps = WIDTH // units
    return np.tile(mask, reps)


def neuron_masks(task_names: list[str]) -> np.ndarray:
    """Binary masks, shape ``(tasks, 4, 256)``."""
    hints = _minilm_vectors([hint_for(name) for name in task_names])
    unique = np.stack(list({tuple(row): row for row in hints}.values()))
    out = np.zeros((len(task_names), N_LAYERS, WIDTH), dtype=np.float32)
    for layer in range(N_LAYERS):
        som = _train_som(unique, seed=100 + layer)
        for task, embedding in enumerate(hints):
            out[task, layer] = _som_mask(som, embedding)
    return out


def _active(mask: jax.Array):
    """Weights that this task's neurons actually use. ``mask`` is ``(4, 256)``."""
    m0, m1, m2, m3 = mask
    k0 = jnp.broadcast_to(m0, (OBS_BODY, WIDTH))
    k1 = jnp.minimum(m0[:, None], m1[None, :])
    k2 = jnp.minimum(m1[:, None], m2[None, :])
    k3 = jnp.minimum(m2[:, None], m3[None, :])
    mu = jnp.broadcast_to(m3[:, None], (WIDTH, ACTION_DIM))
    return (k0, m0, k1, m1, k2, m2, k3, m3, mu)


def empty_pack(masks: np.ndarray) -> WavePack:
    tasks = masks.shape[0]
    ones_k0 = jnp.ones((OBS_BODY, WIDTH), dtype=jnp.float32)
    ones_k = jnp.ones((WIDTH, WIDTH), dtype=jnp.float32)
    ones_b = jnp.ones((WIDTH,), dtype=jnp.float32)
    ones_mu = jnp.ones((WIDTH, ACTION_DIM), dtype=jnp.float32)
    zeros_k0 = jnp.zeros((tasks, OBS_BODY, WIDTH), dtype=jnp.float32)
    zeros_k = jnp.zeros((tasks, WIDTH, WIDTH), dtype=jnp.float32)
    zeros_b = jnp.zeros((tasks, WIDTH), dtype=jnp.float32)
    zeros_mu = jnp.zeros((tasks, WIDTH, ACTION_DIM), dtype=jnp.float32)
    return WavePack(
        neuron_mask=jnp.asarray(masks),
        beta=jnp.ones((tasks, N_LAYERS + 1), dtype=jnp.float32),
        ov_k0=zeros_k0,
        ov_b0=zeros_b,
        ov_k1=zeros_k,
        ov_b1=zeros_b,
        ov_k2=zeros_k,
        ov_b2=zeros_b,
        ov_k3=zeros_k,
        ov_b3=zeros_b,
        ov_mu=zeros_mu,
        param_k0=ones_k0,
        param_b0=ones_b,
        param_k1=ones_k,
        param_b1=ones_b,
        param_k2=ones_k,
        param_b2=ones_b,
        param_k3=ones_k,
        param_b3=ones_b,
        param_mu=ones_mu,
    )


def _beta_value(overlap: float, forward: float, adaptive: bool, default: float) -> float:
    if forward <= 0:
        return float(default)
    confidence = 1.0 - overlap / forward
    if not adaptive:
        return float(default)
    if confidence < 0.7:
        return float(1.0 / (1.0 + np.exp(-confidence)) - 0.3)
    return 0.5


def prepare_task(pack: WavePack, task: int, *, adaptive: bool, default_beta: float) -> tuple[WavePack, list[float]]:
    """Fill this task's overlap and beta from the neurons frozen so far."""
    active = _active(pack.neuron_mask[task])
    frozen = (
        1.0 - pack.param_k0,
        1.0 - pack.param_b0,
        1.0 - pack.param_k1,
        1.0 - pack.param_b1,
        1.0 - pack.param_k2,
        1.0 - pack.param_b2,
        1.0 - pack.param_k3,
        1.0 - pack.param_b3,
        1.0 - pack.param_mu,
    )
    overlap = tuple(act * fr for act, fr in zip(active, frozen, strict=True))
    # Beta uses kernels only: layers 0..3 and the mean kernel.
    kernel_slots = (0, 2, 4, 6, 8)
    betas = []
    for slot in kernel_slots:
        forward = float(jax.device_get(jnp.sum(active[slot])))
        shared = float(jax.device_get(jnp.sum(overlap[slot])))
        betas.append(_beta_value(shared, forward, adaptive, default_beta))
    beta_row = jnp.asarray(betas, dtype=jnp.float32)
    pack = pack._replace(
        beta=pack.beta.at[task].set(beta_row),
        ov_k0=pack.ov_k0.at[task].set(overlap[0]),
        ov_b0=pack.ov_b0.at[task].set(overlap[1]),
        ov_k1=pack.ov_k1.at[task].set(overlap[2]),
        ov_b1=pack.ov_b1.at[task].set(overlap[3]),
        ov_k2=pack.ov_k2.at[task].set(overlap[4]),
        ov_b2=pack.ov_b2.at[task].set(overlap[5]),
        ov_k3=pack.ov_k3.at[task].set(overlap[6]),
        ov_b3=pack.ov_b3.at[task].set(overlap[7]),
        ov_mu=pack.ov_mu.at[task].set(overlap[8]),
    )
    return pack, betas


def freeze_task(pack: WavePack, task: int) -> WavePack:
    """Stop gradients through every weight this task used."""
    active = _active(pack.neuron_mask[task])
    return pack._replace(
        param_k0=jnp.minimum(pack.param_k0, 1.0 - active[0]),
        param_b0=jnp.minimum(pack.param_b0, 1.0 - active[1]),
        param_k1=jnp.minimum(pack.param_k1, 1.0 - active[2]),
        param_b1=jnp.minimum(pack.param_b1, 1.0 - active[3]),
        param_k2=jnp.minimum(pack.param_k2, 1.0 - active[4]),
        param_b2=jnp.minimum(pack.param_b2, 1.0 - active[5]),
        param_k3=jnp.minimum(pack.param_k3, 1.0 - active[6]),
        param_b3=jnp.minimum(pack.param_b3, 1.0 - active[7]),
        param_mu=jnp.minimum(pack.param_mu, 1.0 - active[8]),
    )


def trainable_fraction(pack: WavePack) -> float:
    leaves = (
        pack.param_k0,
        pack.param_b0,
        pack.param_k1,
        pack.param_b1,
        pack.param_k2,
        pack.param_b2,
        pack.param_k3,
        pack.param_b3,
        pack.param_mu,
    )
    total = sum(int(leaf.size) for leaf in leaves)
    free = sum(float(jax.device_get(jnp.sum(leaf))) for leaf in leaves)
    return free / total


class WaveActor(nn.Module):
    """Four-layer actor. Hidden units are masked, overlap weights are scaled.

    LayerNorm, the mean bias and log std belong to one task. The task index
    selects them, so a later mask cannot move an earlier task's noise.
    The first-layer mask is applied again after tanh. LayerNorm's affine
    bias would otherwise revive the masked units, and the next layer would
    read them through weights that the freeze does not protect.
    """

    num_tasks: int

    @nn.compact
    def __call__(
        self,
        body: jax.Array,
        task: jax.Array,
        mask: jax.Array,
        beta: jax.Array,
        ov_k0: jax.Array,
        ov_b0: jax.Array,
        ov_k1: jax.Array,
        ov_b1: jax.Array,
        ov_k2: jax.Array,
        ov_b2: jax.Array,
        ov_k3: jax.Array,
        ov_b3: jax.Array,
        ov_mu: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        def dense(name: str, x, ov_k, ov_b, beta_k, width: int):
            kernel = self.param(f"{name}_kernel", _GLOROT, (x.shape[-1], width))
            bias = self.param(f"{name}_bias", nn.initializers.zeros, (width,))
            scale_k = 1.0 - ov_k + ov_k * beta_k[:, None, None]
            scale_b = 1.0 - ov_b + ov_b * beta_k[:, None]
            y = jnp.einsum("bi,bio->bo", x, kernel[None] * scale_k)
            return y + bias[None] * scale_b

        x = dense("h0", body, ov_k0, ov_b0, beta[:, 0], WIDTH)
        x = x * mask[:, 0, :]
        mean = jnp.mean(x, axis=-1, keepdims=True)
        var = jnp.mean((x - mean) ** 2, axis=-1, keepdims=True)
        x = (x - mean) * jax.lax.rsqrt(var + jnp.float32(1e-3))
        ln_scale = self.param("ln_scale", nn.initializers.ones, (self.num_tasks, WIDTH))
        ln_bias = self.param("ln_bias", nn.initializers.zeros, (self.num_tasks, WIDTH))
        x = x * ln_scale[task] + ln_bias[task]
        x = nn.tanh(x)
        x = x * mask[:, 0, :]
        x = dense("h1", x, ov_k1, ov_b1, beta[:, 1], WIDTH)
        x = nn.leaky_relu(x * mask[:, 1, :], negative_slope=0.2)
        x = dense("h2", x, ov_k2, ov_b2, beta[:, 2], WIDTH)
        x = nn.leaky_relu(x * mask[:, 2, :], negative_slope=0.2)
        x = dense("h3", x, ov_k3, ov_b3, beta[:, 3], WIDTH)
        x = nn.leaky_relu(x * mask[:, 3, :], negative_slope=0.2)

        mu_kernel = self.param("mu_kernel", _GLOROT, (WIDTH, ACTION_DIM))
        mu_bias = self.param("mu_bias", nn.initializers.zeros, (self.num_tasks, ACTION_DIM))
        mu_scale = 1.0 - ov_mu + ov_mu * beta[:, 4][:, None, None]
        mu = jnp.einsum("bi,bio->bo", x, mu_kernel[None] * mu_scale) + mu_bias[task]
        log_kernel = self.param("log_std_kernel", _GLOROT, (self.num_tasks, WIDTH, ACTION_DIM))
        log_bias = self.param("log_std_bias", nn.initializers.zeros, (self.num_tasks, ACTION_DIM))
        log_std = jnp.einsum("bi,bio->bo", x, log_kernel[task]) + log_bias[task]
        log_std = jnp.clip(log_std, LOG_STD_MIN, LOG_STD_MAX)
        return mu, log_std


def _side(pack: WavePack, task: jax.Array):
    return (
        pack.neuron_mask[task],
        pack.beta[task],
        pack.ov_k0[task],
        pack.ov_b0[task],
        pack.ov_k1[task],
        pack.ov_b1[task],
        pack.ov_k2[task],
        pack.ov_b2[task],
        pack.ov_k3[task],
        pack.ov_b3[task],
        pack.ov_mu[task],
    )


class WaveSAC(SAC):
    def __init__(self, num_tasks: int, **sac_kwargs):
        super().__init__(num_tasks, **sac_kwargs)
        self.actor = WaveActor(num_tasks=num_tasks)

    def init(self, rng: jax.Array):
        body = jnp.zeros((1, OBS_BODY), dtype=jnp.float32)
        side = (
            jnp.ones((1, N_LAYERS, WIDTH), dtype=jnp.float32),
            jnp.ones((1, N_LAYERS + 1), dtype=jnp.float32),
            jnp.zeros((1, OBS_BODY, WIDTH), dtype=jnp.float32),
            jnp.zeros((1, WIDTH), dtype=jnp.float32),
            jnp.zeros((1, WIDTH, WIDTH), dtype=jnp.float32),
            jnp.zeros((1, WIDTH), dtype=jnp.float32),
            jnp.zeros((1, WIDTH, WIDTH), dtype=jnp.float32),
            jnp.zeros((1, WIDTH), dtype=jnp.float32),
            jnp.zeros((1, WIDTH, WIDTH), dtype=jnp.float32),
            jnp.zeros((1, WIDTH), dtype=jnp.float32),
            jnp.zeros((1, WIDTH, ACTION_DIM), dtype=jnp.float32),
        )
        action = jnp.zeros((1, ACTION_DIM), dtype=jnp.float32)
        obs = jnp.zeros((1, OBS_BODY + self.num_tasks), dtype=jnp.float32)
        r1, r2, r3 = jax.random.split(rng, 3)
        task = jnp.zeros((1,), dtype=jnp.int32)
        params = Params(
            actor=self.actor.init(r1, body, task, *side),
            critic1=self.critic.init(r2, obs, action),
            critic2=self.critic.init(r3, obs, action),
            log_alpha=jnp.ones((self.num_tasks, 1), dtype=jnp.float32),
        )
        targets = Targets(critic1=params.critic1, critic2=params.critic2)
        return params, targets, self.tx.init(params)

    def reinit_non_actor(self, params: Params, rng: jax.Array):
        """New critics and temperature. The actor weights stay."""
        fresh, _targets, _opt = self.init(rng)
        params = params._replace(
            critic1=fresh.critic1,
            critic2=fresh.critic2,
            log_alpha=fresh.log_alpha,
        )
        targets = Targets(critic1=params.critic1, critic2=params.critic2)
        return params, targets, self.tx.init(params)

    def forward(self, actor_params, body: jax.Array, task: jax.Array, pack: WavePack):
        return self.actor.apply(actor_params, body, task, *_side(pack, task))

    def act(self, actor_params, obs: jax.Array, rng: jax.Array, *, deterministic: bool) -> jax.Array:
        carry: ActorCarry = actor_params
        task = jnp.argmax(obs[:, OBS_BODY:], axis=-1)
        mu, log_std = self.forward(carry.params, obs[:, :OBS_BODY], task, carry.pack)
        if deterministic:
            return jnp.tanh(mu)
        raw = mu + jax.random.normal(rng, mu.shape) * jnp.exp(log_std)
        action, _logp = _squash(raw, jnp.zeros(raw.shape[:1]))
        return action

    def _mask_actor_grads(self, grads, pack: WavePack):
        table = {
            "h0_kernel": pack.param_k0,
            "h0_bias": pack.param_b0,
            "h1_kernel": pack.param_k1,
            "h1_bias": pack.param_b1,
            "h2_kernel": pack.param_k2,
            "h2_bias": pack.param_b2,
            "h3_kernel": pack.param_k3,
            "h3_bias": pack.param_b3,
            "mu_kernel": pack.param_mu,
        }

        def one(path, leaf):
            name = getattr(path[-1], "key", None)
            if name in table:
                return leaf * table[name]
            return leaf

        return jax.tree_util.tree_map_with_path(one, grads)

    def wave_update(self, params: Params, targets: Targets, opt_state, batch: dict, rng, pack: WavePack):
        rng_pi, rng_next = jax.random.split(rng)
        obs = batch["obs"]
        task = jnp.argmax(obs[:, OBS_BODY:], axis=-1)
        body = obs[:, :OBS_BODY]
        next_body = batch["next_obs"][:, :OBS_BODY]
        next_task = jnp.argmax(batch["next_obs"][:, OBS_BODY:], axis=-1)
        action = batch["action"]
        reward = batch["reward"]
        done = batch["done"]
        one_hot = obs[:, OBS_BODY:]

        def alpha_per(log_alpha):
            return jnp.squeeze(one_hot @ log_alpha, axis=-1)

        def sample(actor_params, inputs, tasks, key):
            mu, log_std = self.forward(actor_params, inputs, tasks, pack)
            raw = mu + jax.random.normal(key, mu.shape) * jnp.exp(log_std)
            logp = _gaussian_logprob(raw, mu, log_std)
            return _squash(raw, logp)

        def actor_loss(actor_params):
            pi, logp = sample(actor_params, body, task, rng_pi)
            q1 = self.critic.apply(params.critic1, obs, pi)
            q2 = self.critic.apply(params.critic2, obs, pi)
            alpha = jax.lax.stop_gradient(jnp.exp(alpha_per(params.log_alpha)))
            sac_loss = jnp.mean(alpha * logp - jnp.minimum(q1, q2))
            return sac_loss, (sac_loss, logp)

        def critic_loss(box: Critics):
            pi_next, logp_next = sample(params.actor, next_body, next_task, rng_next)
            tq1 = self.critic.apply(targets.critic1, batch["next_obs"], pi_next)
            tq2 = self.critic.apply(targets.critic2, batch["next_obs"], pi_next)
            alpha = jax.lax.stop_gradient(jnp.exp(alpha_per(params.log_alpha)))
            backup = jax.lax.stop_gradient(
                reward + self.gamma * (1.0 - done) * (jnp.minimum(tq1, tq2) - alpha * logp_next)
            )
            q1 = self.critic.apply(box.critic1, obs, action)
            q2 = self.critic.apply(box.critic2, obs, action)
            q1_loss = 0.5 * jnp.mean((q1 - backup) ** 2)
            q2_loss = 0.5 * jnp.mean((q2 - backup) ** 2)
            return q1_loss + q2_loss, (q1_loss, q2_loss)

        actor_grads, (pi_loss, logp) = jax.grad(actor_loss, has_aux=True)(params.actor)
        actor_grads = self._mask_actor_grads(actor_grads, pack)
        critic_grads, (q1_loss, q2_loss) = jax.grad(critic_loss, has_aux=True)(
            Critics(params.critic1, params.critic2)
        )

        def alpha_only(log_alpha):
            per = alpha_per(log_alpha)
            return -jnp.mean(per * jax.lax.stop_gradient(logp + self.target_entropy))

        alpha_loss, alpha_grads = jax.value_and_grad(alpha_only)(params.log_alpha)
        grads = Params(actor_grads, critic_grads.critic1, critic_grads.critic2, alpha_grads)
        updates, opt_state = self.tx.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)

        def blend(target, online):
            return jax.tree.map(
                lambda left, right: self.polyak * left + (1.0 - self.polyak) * right, target, online
            )

        targets = Targets(
            critic1=blend(targets.critic1, params.critic1),
            critic2=blend(targets.critic2, params.critic2),
        )
        metrics = {
            "pi_loss": pi_loss,
            "q1_loss": q1_loss,
            "q2_loss": q2_loss,
            "alpha_loss": alpha_loss,
            "bc_loss": jnp.float32(0.0),
        }
        return params, targets, opt_state, metrics


def make_wave_updater(agent: WaveSAC, batch_size: int):
    from cw_sac import buffer as replay

    metric_keys = ("pi_loss", "q1_loss", "q2_loss", "alpha_loss", "bc_loss")

    @jax.jit
    def run(params, targets, opt_state, buf, rng, n_updates, pack):
        zeros = {key: jnp.array(0.0, dtype=jnp.float32) for key in metric_keys}

        def cond(carry):
            return carry[0] < n_updates

        def body(carry):
            i, params, targets, opt_state, rng, _metrics = carry
            rng, sample_rng, update_rng = jax.random.split(rng, 3)
            batch = replay.sample(buf, sample_rng, batch_size)
            params, targets, opt_state, metrics = agent.wave_update(
                params, targets, opt_state, batch, update_rng, pack
            )
            return i + 1, params, targets, opt_state, rng, metrics

        _, params, targets, opt_state, rng, metrics = jax.lax.while_loop(
            cond,
            body,
            (jnp.array(0, dtype=jnp.int32), params, targets, opt_state, rng, zeros),
        )
        return params, targets, opt_state, rng, metrics

    return run


def make_distill_updater(agent: WaveSAC, batch_size: int):
    """Push the free neurons of the new mask toward N(0, I) on the previous replay."""
    from cw_sac import buffer as replay

    @jax.jit
    def run(params, opt_state, buf, rng, n_updates, task, pack):
        def cond(carry):
            return carry[0] < n_updates

        def body(carry):
            i, params, opt_state, rng, loss = carry
            rng, sample_rng, _update_rng = jax.random.split(rng, 3)
            batch = replay.sample(buf, sample_rng, batch_size)
            body_obs = batch["obs"][:, :OBS_BODY]
            tasks = jnp.full((body_obs.shape[0],), task)

            def loss_fn(actor_params):
                mu, log_std = agent.forward(actor_params, body_obs, tasks, pack)
                means = jnp.tanh(mu)
                std = jnp.exp(log_std)
                return jnp.mean(-0.5 + jnp.log(1.0 / std) + 0.5 * (std ** 2 + means ** 2))

            grads = jax.grad(loss_fn)(params.actor)
            grads = agent._mask_actor_grads(grads, pack)
            full = Params(
                grads,
                jax.tree.map(jnp.zeros_like, params.critic1),
                jax.tree.map(jnp.zeros_like, params.critic2),
                jnp.zeros_like(params.log_alpha),
            )
            updates, opt_state = agent.tx.update(full, opt_state, params)
            params = optax.apply_updates(params, updates)
            return i + 1, params, opt_state, rng, loss_fn(params.actor)

        _, params, opt_state, rng, loss = jax.lax.while_loop(
            cond,
            body,
            (jnp.array(0, dtype=jnp.int32), params, opt_state, rng, jnp.float32(0.0)),
        )
        return params, opt_state, rng, loss

    return run


def make_wave_collect(agent: WaveSAC, env, num_envs: int, task_idx: int):
    """Previous masks act during the warmup. Stored rows belong to this task."""
    num_tasks = agent.num_tasks

    @partial(jax.jit, static_argnames=("n_steps",))
    def collect(state, rng, carry, n_steps, task_env_steps, start_steps, ep_ret, ep_succ):
        def body(scan_carry, _):
            state, rng, ep_ret, ep_succ, step_i, sums = scan_carry
            rng, act_rng, id_rng = jax.random.split(rng, 3)
            use_prev = (task_env_steps + step_i * num_envs) < start_steps
            prev = jax.random.randint(id_rng, (num_envs,), 0, max(task_idx, 1))
            obs_prev = obs_with_task(state.obs, prev, num_tasks)
            obs_cur = obs_with_task(state.obs, jnp.int32(task_idx), num_tasks)
            obs = jax.lax.cond(use_prev, lambda: obs_prev, lambda: obs_cur)
            action = agent.act(carry, obs, act_rng, deterministic=False)
            nxt = jax.vmap(env.step)(state, action)
            done = (nxt.truncated + nxt.terminated) > 0
            ep_succ = ep_succ | (nxt.metrics["success"] >= 1.0)
            ep_ret = ep_ret + nxt.reward.astype(jnp.float32)
            transition = {
                "obs": obs_cur,
                "action": action,
                "next_obs": obs_with_task(nxt.obs, jnp.int32(task_idx), num_tasks),
                "reward": nxt.reward.astype(jnp.float32),
                "done": nxt.terminated.astype(jnp.float32),
            }
            succ_sum, ret_sum, count, rew_sum = sums
            done_f = done.astype(jnp.float32)
            sums = (
                succ_sum + jnp.sum(jnp.where(done, ep_succ.astype(jnp.float32), 0.0)),
                ret_sum + jnp.sum(jnp.where(done, ep_ret, 0.0)),
                count + jnp.sum(done_f),
                rew_sum + jnp.sum(transition["reward"]),
            )
            ep_succ = jnp.where(done, jnp.zeros_like(ep_succ), ep_succ)
            ep_ret = jnp.where(done, jnp.zeros_like(ep_ret), ep_ret)
            return (nxt, rng, ep_ret, ep_succ, step_i + 1, sums), transition

        init_sums = tuple(jnp.array(0.0, dtype=jnp.float32) for _ in range(4))
        (state, rng, ep_ret, ep_succ, _, sums), transitions = jax.lax.scan(
            body,
            (state, rng, ep_ret, ep_succ, jnp.array(0, dtype=jnp.int32), init_sums),
            None,
            length=n_steps,
        )
        return state, rng, ep_ret, ep_succ, transitions, sums

    return collect
