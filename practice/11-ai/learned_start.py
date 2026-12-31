"""Can a neural network speed up a solver? A Fourier neural operator guesses, conjugate gradients finish.

    pip install numpy scipy jax
    python learned_start.py            about four minutes on four CPU cores, much less on a GPU

Problem     -div(k grad u) = 1 on the unit square, u = 0 on the edge, random conductivity k, 64 x 64 cells.
Network     Fourier neural operator: input log k and the two coordinates, output u.
Test        100 conductivity fields that the network has never seen.
Question    How many iterations does CG save when it starts from the network's guess instead of zero?
"""
import json
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

N, TRAIN, TEST = 64, 1000, 100
WIDTH, MODES, LAYERS, BATCH, STEPS = 24, 12, 4, 20, int(sys.argv[1]) if len(sys.argv) > 1 else 3000
rng = np.random.default_rng(1)


# ---------- data from an ordinary solver ----------
def conductivity():
    """exp of a smooth random field; the largest value is typically 10 to 100 times the smallest."""
    f = np.fft.fftfreq(N, 1 / N)
    power = (f[:, None] ** 2 + f[None, :] ** 2 + 9.0) ** -1.5
    field = np.fft.ifft2(np.fft.fft2(rng.standard_normal((N, N))) * power).real
    return np.exp(field / field.std())


def matrix(k):
    """Cell-centred finite volumes with the harmonic mean of k on every face."""
    h2 = N * N
    east, north = 2 * k[:, 1:] * k[:, :-1] / (k[:, 1:] + k[:, :-1]) * h2, 2 * k[1:] * k[:-1] / (k[1:] + k[:-1]) * h2
    diag = np.zeros((N, N))
    diag[:, 1:] += east; diag[:, :-1] += east; diag[1:] += north; diag[:-1] += north
    diag[:, 0] += 2 * k[:, 0] * h2; diag[:, -1] += 2 * k[:, -1] * h2; diag[0] += 2 * k[0] * h2; diag[-1] += 2 * k[-1] * h2
    e = np.zeros((N, N)); e[:, :-1] = -east
    s = -north.ravel()
    return sp.diags([diag.ravel(), e.ravel()[:-1], e.ravel()[:-1], s, s], [0, 1, -1, N, -N], format="csc")


def cg(A, b, x, tol=1e-8):
    """Jacobi-preconditioned conjugate gradients. The residual is measured against the right-hand side for every start."""
    d, r = 1 / A.diagonal(), b - A @ x
    z = d * r
    p, rz, stop, it = z.copy(), r @ z, tol * np.linalg.norm(b), 0
    while np.linalg.norm(r) > stop:
        q = A @ p
        a = rz / (p @ q)
        x, r = x + a * p, r - a * q
        z = d * r
        new = r @ z
        p, rz, it = z + new / rz * p, new, it + 1
    return x, it


t = time.perf_counter()
K = np.stack([conductivity() for _ in range(TRAIN + TEST)])
b = np.ones(N * N)
U = np.stack([spla.spsolve(matrix(k), b).reshape(N, N) for k in K])
make_data = time.perf_counter() - t
print(f"data: {TRAIN + TEST} solved cases in {make_data:.1f} s")

grid = (np.arange(N) + 0.5) / N
def features(k):
    n = len(k)
    return np.stack([np.log(k), np.broadcast_to(grid[None, None, :], (n, N, N)), np.broadcast_to(grid[None, :, None], (n, N, N))], -1).astype(np.float32)
scale = U[:TRAIN].std()
x_train, y_train, x_test, y_test = features(K[:TRAIN]), (U[:TRAIN] / scale).astype(np.float32), features(K[TRAIN:]), U[TRAIN:]


# ---------- the network ----------
def init(key):
    keys = iter(jax.random.split(key, 100))
    dense = lambda a, c: {"w": jax.random.normal(next(keys), (a, c)) / np.sqrt(a), "b": jnp.zeros(c)}
    spectral = lambda: jax.random.normal(next(keys), (2, 2, MODES, MODES, WIDTH, WIDTH)) / WIDTH      # real and imaginary part, low and high rows
    return {"in": dense(3, WIDTH), "layers": [{"spectral": spectral(), "local": dense(WIDTH, WIDTH)} for _ in range(LAYERS)], "mid": dense(WIDTH, 64), "out": dense(64, 1)}


def network(p, x):
    apply = lambda d, v: v @ d["w"] + d["b"]
    v = apply(p["in"], x)
    for i, layer in enumerate(p["layers"]):
        f = jnp.fft.rfft2(v, axes=(1, 2))
        w = layer["spectral"][0] + 1j * layer["spectral"][1]
        g = jnp.zeros_like(f)
        g = g.at[:, :MODES, :MODES].set(jnp.einsum("bxyi,xyio->bxyo", f[:, :MODES, :MODES], w[0]))
        g = g.at[:, -MODES:, :MODES].set(jnp.einsum("bxyi,xyio->bxyo", f[:, -MODES:, :MODES], w[1]))
        v = jnp.fft.irfft2(g, s=(N, N), axes=(1, 2)) + apply(layer["local"], v)
        v = jax.nn.gelu(v) if i < LAYERS - 1 else v
    return apply(p["out"], jax.nn.gelu(apply(p["mid"], v)))[..., 0]


def loss(p, x, y):
    u = network(p, x)
    return jnp.mean(jnp.sqrt(jnp.sum((u - y) ** 2, (1, 2)) / jnp.sum(y**2, (1, 2))))                    # mean relative error


@jax.jit
def train_step(p, m, v, i, x, y):
    e, g = jax.value_and_grad(loss)(p, x, y)
    rate = 2e-3 * 0.5 * (1 + jnp.cos(jnp.pi * i / STEPS))                                               # Adam with a cosine schedule
    m = jax.tree.map(lambda a, b: 0.9 * a + 0.1 * b, m, g)
    v = jax.tree.map(lambda a, b: 0.999 * a + 0.001 * b * b, v, g)
    p = jax.tree.map(lambda a, b, c: a - rate * (b / (1 - 0.9 ** (i + 1))) / (jnp.sqrt(c / (1 - 0.999 ** (i + 1))) + 1e-8), p, m, v)
    return p, m, v, e


p = init(jax.random.key(0))
m = v = jax.tree.map(jnp.zeros_like, p)
parameters = sum(a.size for a in jax.tree.leaves(p))
print(f"network: {parameters} real parameters on {jax.devices()[0].platform.upper()}")
t = time.perf_counter()
history = []
for i in range(STEPS):
    pick = rng.integers(0, TRAIN, BATCH)
    p, m, v, e = train_step(p, m, v, i, x_train[pick], y_train[pick])
    if i % 100 == 0 or i == STEPS - 1:
        history.append((i, float(e)))
        if i % 500 == 0:
            print(f"  step {i:5d}   training error {float(e):.4f}   {time.perf_counter() - t:6.1f} s", flush=True)
training = time.perf_counter() - t

# ---------- the honest test ----------
predict = jax.jit(network)
predict(p, x_test[:1]).block_until_ready()
rows = []
for k, x, u in zip(K[TRAIN:], x_test, y_test):
    A = matrix(k)
    t0 = time.perf_counter(); guess = np.asarray(predict(p, x[None]))[0].astype(float) * scale; t1 = time.perf_counter()
    zero, it0 = cg(A, b, np.zeros(N * N)); t2 = time.perf_counter()
    warm, it1 = cg(A, b, guess.ravel()); t3 = time.perf_counter()
    spla.spsolve(A, b); t4 = time.perf_counter()
    rows.append((np.linalg.norm(guess - u) / np.linalg.norm(u), it0, it1, t1 - t0, t2 - t1, t3 - t2, t4 - t3, np.linalg.norm(b - A @ guess.ravel()) / np.linalg.norm(b)))
R = np.array(rows)
out = dict(train=TRAIN, test=TEST, n=N, width=WIDTH, modes=MODES, layers=LAYERS, batch=BATCH, steps=STEPS, parameters=parameters, data_seconds=make_data, training_seconds=training,
           error_mean=R[:, 0].mean(), error_worst=R[:, 0].max(), guess_residual=R[:, 7].mean(), iterations_zero=R[:, 1].mean(), iterations_guess=R[:, 2].mean(),
           ms_network=1e3 * np.median(R[:, 3]), ms_cg_zero=1e3 * np.median(R[:, 4]), ms_cg_guess=1e3 * np.median(R[:, 5]), ms_direct=1e3 * np.median(R[:, 6]), history=history)
print(f"training {training:.0f} s")
print(f"error of the guess: mean {out['error_mean']:.2%}, worst {out['error_worst']:.2%}; its residual {out['guess_residual']:.2f} of the right-hand side")
print(f"CG iterations to 1e-8: from zero {out['iterations_zero']:.0f}, from the guess {out['iterations_guess']:.0f}")
print(f"time per case: network {out['ms_network']:.1f} ms, CG from zero {out['ms_cg_zero']:.1f} ms, CG from the guess {out['ms_cg_guess']:.1f} ms, sparse direct solver {out['ms_direct']:.1f} ms")
json.dump(out, open("learned_start.json", "w"), indent=1, default=float)
