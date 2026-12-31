"""Differentiable simulation: find an unknown heat source from temperatures at a few sensors.

    pip install numpy jax
    python inverse_heat.py

The solver is ordinary explicit finite differences, written in JAX. Because every operation has a known
derivative, jax.grad returns the gradient with respect to all source values from about one extra backward run.
Finite differences would need one extra run per unknown. No neural network is involved.
"""
import time

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

n, steps, r = 33, 300, 0.2                         # 31 x 31 unknown source values
x = jnp.linspace(0, 1, n)
X, Y = jnp.meshgrid(x, x)
inside = (X > 0) & (X < 1) & (Y > 0) & (Y < 1)
truth = inside * (jnp.exp(-60 * ((X - 0.3) ** 2 + (Y - 0.6) ** 2)) + 0.7 * jnp.exp(-60 * ((X - 0.7) ** 2 + (Y - 0.35) ** 2)))
sensors = (slice(2, None, 4), slice(2, None, 4))   # 8 x 8 sensors


def simulate(source):
    """Temperatures at the sensors, at three times."""
    def step(u, _):
        lap = u[1:-1, :-2] + u[1:-1, 2:] + u[:-2, 1:-1] + u[2:, 1:-1] - 4 * u[1:-1, 1:-1]
        return u.at[1:-1, 1:-1].add(r * lap + 0.01 * source[1:-1, 1:-1]), None
    u, seen = jnp.zeros((n, n)), []
    for _ in range(3):
        u = jax.lax.scan(step, u, None, length=steps // 3)[0]
        seen.append(u[sensors])
    return jnp.stack(seen)


noise = 0.002
data = simulate(truth) + noise * jax.random.normal(jax.random.key(0), (3, 8, 8))


def loss(source):
    rough = jnp.sum(jnp.diff(source, axis=0) ** 2) + jnp.sum(jnp.diff(source, axis=1) ** 2)
    return jnp.sum((simulate(source) - data) ** 2) + 1e-5 * rough


value_and_grad = jax.jit(jax.value_and_grad(loss))
loss_only = jax.jit(loss)

# Is the gradient right? Compare one entry with a central difference.
guess = 0.1 * inside
_, g = value_and_grad(guess)
e = 1e-5
j, i = 18, 11
numeric = (loss_only(guess.at[j, i].add(e)) - loss_only(guess.at[j, i].add(-e))) / (2 * e)
print(f"gradient at one point: automatic {g[j, i]:.10f}   finite difference {numeric:.10f}")


def clock(f):
    f()
    t = time.perf_counter()
    for _ in range(20):
        f()
    return (time.perf_counter() - t) / 20


run, both = clock(lambda: loss_only(guess).block_until_ready()), clock(lambda: value_and_grad(guess)[1].block_until_ready())
unknowns = (n - 2) ** 2
print(f"one simulation {1e3 * run:.2f} ms, simulation with all {unknowns} derivatives {1e3 * both:.2f} ms = {both / run:.1f} simulations; finite differences would need {unknowns + 1}")

# The misfit is quadratic in the source, so conjugate gradients on its gradient find the minimum.
zero = jnp.zeros((n, n))
g0 = value_and_grad(zero)[1]
hessian = jax.jit(lambda p: (value_and_grad(p)[1] - g0) * inside)
s, res = zero, -g0 * inside
p, rr = res, jnp.vdot(res, res)
for it in range(200):
    q = hessian(p)
    a = rr / jnp.vdot(p, q)
    s, res = s + a * p, res - a * q
    new = jnp.vdot(res, res)
    p, rr = res + new / rr * p, new
    if rr < 1e-16 * jnp.vdot(g0, g0):
        break
peak = np.unravel_index(np.argmax(np.asarray(s)), s.shape)
print(f"{it + 1} iterations, relative error of the source {float(jnp.linalg.norm(s - truth) / jnp.linalg.norm(truth)):.3f}, "
      f"strongest point at x = {float(x[peak[1]]):.2f}, y = {float(x[peak[0]]):.2f} (true 0.30, 0.60)")
