import jax.numpy as jnp
from jax import jit
import jax.core
import numpy as np
import os
from functools import partial
import matplotlib.pyplot as plt
from dataclasses import dataclass, field

# Use dataclasses to bundle up arguments
@jax.tree_util.register_dataclass
@dataclass(frozen=True)  # This dataclass will only hold constants
class GoalOptions:
    # goal: jnp.ndarray 
    x: float
    y: float
    weight: float 

@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class CBFOptions:
    x: float
    y: float
    rad: float
    weight: float

@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class SimulationOptions:
    steps: int
    rollouts: int
    max_iter: int
    dt: float
    v: float
    max_u: float
    std: float
    lamb: float

# We use a 3D dubins car. Velocity is constant, only control is turn rate
@partial(jit, static_argnums=(1))  
def dynamics_step(x: jnp.ndarray, sim_opts: SimulationOptions):
    px = x[0]
    py = x[1]
    th = x[2]
    return jnp.array([px + sim_opts.v * sim_opts.dt * jnp.cos(th),
                      py + sim_opts.v * sim_opts.dt * jnp.sin(th),
                      th])

@partial(jit, static_argnames=['sim_opts'])
def control_step(x: jnp.ndarray, u: float, sim_opts: SimulationOptions):
    ## --------------- REPLACEMENT FOR IN-PLACE OPERATIONS -------------------
    # While in numpy we could say `x[2] += 3`, that mutates `x` which could 
    # create side-effects. In JAX, when we want to 'mutate' or 'replace' 
    # values at certain indices, we use the `.at` property. 
    return x.at[2].add(
        jnp.clip(u, -sim_opts.max_u, sim_opts.max_u) * sim_opts.dt
        )

@partial(jit, static_argnames=['sim_opts', 'cbf_opts'])
def sample_trajectory(x0: jnp.ndarray, u: jnp.ndarray,
                      sim_opts: SimulationOptions, goal_opts: GoalOptions,
                      cbf_opts: CBFOptions):
    '''Samples a single trajectory'''
    def time_step(x, u):
        x = control_step(x, u, sim_opts)
        x = dynamics_step(x, sim_opts)
        return x, x
    # --------------------- SCAN EXAMPLE -------------------------------------
    # `scan` is a control-flow primitive similar to `map`, however you can 
    # 'carry' a value forward and you don't ~necessarily~ need an array to map
    # over--an integer length works as well.
    #
    # The function used in scan (`time_step`` here) takes two arguments and
    # returns two values. Note that each arg+return could be a tuple containing
    # many things.
    #
    # The first input argument is the 'carry', and the second is the value of 
    # the array you're mapping over (if you're mapping over an array). This 
    # function must return a new carry value, and a value to append to the 
    # output array.
    #
    # In this example, we map over an array of control actions representing a 
    # time series. We *carry* the state (`x`), and at each iteration it's 
    # updated based on the previous `x` and this iteration's control action.
    # Our carry and our append is the same in this case.

    # _ is last carry value, traj is the array we built
    _, traj = jax.lax.scan(time_step,  # Callable
                        x0,         # Initial 'carry' value
                        u)          # Array to scan through
    
    # Score trajectory
    return traj, score(traj, u, goal_opts, cbf_opts)

#  --------------------  VMAP EXAMPLE  -------------------------------------
sample_trajectory_v = jax.vmap(sample_trajectory,  # Callable
                               # Mapped input axes:
                               # We want to map over a bunch of different u's
                               # but only need one copy of everything else
                               in_axes=(None, 0, None, None, None))  

@partial(jit, static_argnames=['sim_opts', 'cbf_opts'])
def mppi_step(key: jnp.array, x0: jnp.ndarray, u0: jnp.ndarray,
              sim_opts: SimulationOptions, goal_opts: GoalOptions,
              cbf_opts: CBFOptions):
    '''Run hundreds of perturbed trajectories, score them, and combine 
    perturbations'''
    # Random noise to be added to input control vector
    perturbations = (jax.random.normal(key, (sim_opts.rollouts, u0.shape[0])) 
                     * sim_opts.std)

    # Normal np broadcasting rules apply in JAX
    # perturbations:   [rollouts x steps]
    # u0:                         [steps]
    # + ---------->    [rollouts x steps]
    perturbed_u = u0 + perturbations

    # Use *vmapped* trajectory sampling to sample a lot of trajectories 
    # in parallel
    traj, score = sample_trajectory_v(x0, perturbed_u, 
                                      sim_opts, goal_opts, cbf_opts)
    w = jax.nn.softmax(-score / sim_opts.lamb)

    # More broadcasting:
    # perturbations.T:    [steps x rollouts]
    # score:                      [rollouts]
    # * ---------->       [steps x rollouts]
    # sum([steps x rollouts], axis=1) squeezes rollouts away
    #       >>>           [steps]
    new_u = u0 + jnp.sum(perturbations.T * w, axis=1) / jnp.sum(w)
    return new_u

@partial(jit, static_argnames=['sim_opts', 'goal_opts', 'cbf_opts'])
def run_mppi(key: jnp.ndarray, x0: jnp.ndarray, u0: jnp.ndarray, 
             sim_opts: SimulationOptions, goal_opts: GoalOptions,
             cbf_opts: CBFOptions):
    
    def step_wrapper(key, x, u):  # Little wrapper to handle state in for i loop
        u = mppi_step(key, x, u, sim_opts, goal_opts, cbf_opts)
        x = control_step(x, u[0], sim_opts)
        x = dynamics_step(x, sim_opts)
        key, _ = jax.random.split(key)
        return (key, x, u), (x, u[0])
    
    # ----------------------- MORE SCAN ---------------------------------
    # This time with no array! We merely provide a length, and JAX initializes
    # an array of 'Nones' to iterate over. We still technically need to take 
    # an array value in our callable, but it's just an unused `_` here.
    xf, traj = jax.lax.scan(lambda carry, _: step_wrapper(*carry),
                            (key, x0, u0),
                            xs=None,
                            length=sim_opts.max_iter)
    return traj

# Trajectory scoring functions
@partial(jit, static_argnames=['cbf_opts'])
def cbf(x: jnp.ndarray, cbf_opts: CBFOptions):
    cbf_val = ((x[:, 0] - cbf_opts.x)**2 + 
               (x[:, 1] - cbf_opts.y)**2 - 
                cbf_opts.rad**2)
    return cbf_opts.weight * jnp.sum(jnp.where(cbf_val < 0, 1, 0) * 10_000)


@partial(jit, static_argnames=[])
def goal_score(x: jnp.ndarray, goal_opts: GoalOptions):
    return goal_opts.weight * jnp.sum(
        jnp.linalg.norm(x[:, :2] - jnp.array([goal_opts.x, goal_opts.y]), 
                            axis=1), axis=0)

@partial(jit, static_argnames=['weight'])
def control_cost(u: jnp.ndarray, weight: float):
    return weight * jnp.sum(jnp.abs(u))

@partial(jit, static_argnames=['cbf_opts'])
def score(x: jnp.ndarray, u: jnp.ndarray, 
          goal_opts: GoalOptions, cbf_opts: CBFOptions):
    return (cbf(x, cbf_opts) +
            goal_score(x, goal_opts))

# Simulation parameters
sim_opts = SimulationOptions(steps=100,
                             max_iter=2000,
                             rollouts=10000,
                             dt=0.01,
                             v=0.6,
                             max_u=3,
                             std=0.1,
                             lamb=1)

# Obstacle setup
cbf_opts = CBFOptions(x=3.,
                      y=3.,
                      rad=2.,
                      weight=10)

# Goal setup
goal_opts = GoalOptions(x=5.,
                        y=5.,
                        weight=10.)

# Initialization
KEY = 11
key = jax.random.key(KEY)
x = jnp.array([0., 0., 0.])
u = jnp.zeros((sim_opts.steps,))

xs, us = run_mppi(key, x, u, sim_opts, goal_opts, cbf_opts)

fig, ax = plt.subplots()
ax.add_patch(plt.Circle((cbf_opts.x, cbf_opts.y), cbf_opts.rad, color='red'))
ax.add_patch(plt.Circle((goal_opts.x, goal_opts.y), 0.2, color='lime'))
plt.scatter(xs[:, 0], xs[:, 1])
plt.show()

# See Jaxpr for run_mppi
print(jax.make_jaxpr(lambda: run_mppi(key, x, u, sim_opts, goal_opts, cbf_opts))())
