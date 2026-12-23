import jax.numpy as jnp

import pyndg.backend as bkd


def ssp2(u, time, dt, f, postproc=lambda x: x):
    u1 = postproc(u + dt * f(u, time))
    return postproc(0.5 * u + 0.5 * u1 + 0.5 * dt * f(u1, time + dt))


def ssp3(u, time, dt, f, postproc=lambda x: x):
    u1 = postproc(u + dt * f(u, time))
    u2 = postproc((3.0 * u + u1 + dt * f(u1, time + dt)) / 4.0)
    return postproc((u + 2.0 * u2 + 2.0 * dt * f(u2, time + 0.5 * dt)) / 3.0)


_A_LS54 = jnp.array(
    [
        0,
        -0.4178904745,
        -1.192151694643,
        -1.697784692471,
        -1.514183444257,
    ],
    dtype=bkd.jnp_prec,
)

_B_LS54 = jnp.array(
    [
        0.1496590219993,
        0.3792103129999,
        0.8229550293869,
        0.6994504559488,
        0.1530572479681,
    ],
    dtype=bkd.jnp_prec,
)

_C_LS54 = jnp.array(
    [
        0,
        0.1496590219993,
        0.3704009573644,
        0.6222557631345,
        0.9582821306748,
    ],
    dtype=bkd.jnp_prec,
)


def ls54(u, time, dt, f, postproc=lambda x: x):
    v = jnp.zeros_like(u)

    # Stage 0
    y0 = f(u, time + _C_LS54[0] * dt)
    v = _A_LS54[0] * v + dt * y0
    u = postproc(u + _B_LS54[0] * v)

    # Stage 1
    y1 = f(u, time + _C_LS54[1] * dt)
    v = _A_LS54[1] * v + dt * y1
    u = postproc(u + _B_LS54[1] * v)

    # Stage 2
    y2 = f(u, time + _C_LS54[2] * dt)
    v = _A_LS54[2] * v + dt * y2
    u = postproc(u + _B_LS54[2] * v)

    # Stage 3
    y3 = f(u, time + _C_LS54[3] * dt)
    v = _A_LS54[3] * v + dt * y3
    u = postproc(u + _B_LS54[3] * v)

    # Stage 4
    y4 = f(u, time + _C_LS54[4] * dt)
    v = _A_LS54[4] * v + dt * y4
    u = postproc(u + _B_LS54[4] * v)

    return u


_TIMESTEPPERS = {"ssp3": ssp3, "ls54": ls54, "ssp2": ssp2}


def get_timestepper(name):
    global _TIMESTEPPERS
    return _TIMESTEPPERS[name]
