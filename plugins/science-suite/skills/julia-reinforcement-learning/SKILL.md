---
name: julia-reinforcement-learning
disable-model-invocation: true
description: Implement reinforcement learning in Julia with ReinforcementLearning.jl. Covers policy gradient methods (PPO, A2C), value-based methods (DQN, DDPG), custom environments, and Lux policy networks. Use when building RL agents or custom environments in Julia.
---

# Julia Reinforcement Learning

> **Precision.** A model of a scientific quantity (PINN, neural ODE, surrogate of a simulation or force field) runs in float64, complex128 and int64. Reduced precision (float32, float16, bfloat16, TF32, int8) is for general ML engineering, and for a scientific model only when the user has explicitly authorized it for a named component, with a float64 reference comparison and a disclosed error.

> **Package state.** `ReinforcementLearning.jl` 0.11 provides environments, spaces, hooks, stop conditions and `run`, but no longer the ready-made agents of 0.10 (`DQNLearner`, `PPOPolicy`, `NeuralNetworkApproximator`, `CircularArraySARTTrajectory`), and 0.10 does not install on Julia 1.13. The agents below are short Lux implementations that use its environments; they were run on 0.11.

## Expert Agent

For RL algorithm design and environment implementation in Julia, delegate to:

- **`julia-ml-hpc`**: Julia ML/HPC specialist for ReinforcementLearning.jl, environments, policy networks, and training loops.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/julia-ml-hpc.md`

## Environment Interface

### Built-in Environments

```julia
using ReinforcementLearning

env = CartPoleEnv()
env = MountainCarEnv()
env = PendulumEnv()
# AtariEnv(; name="pong") also needs `using ArcadeLearningEnvironment`
```

### Environment API

```julia
s = state(env)                     # Current observation
as = action_space(env)             # Available actions
r = reward(env)                    # Last reward
done = is_terminated(env)          # Terminal state?
reset!(env)                        # Reset to initial state
act!(env, action)                  # Step environment (0.10 used env(action))
```

## Custom GridWorld Environment

Full `RLBase` interface implementation:

```julia
using ReinforcementLearning

mutable struct GridWorldEnv <: AbstractEnv
    pos::Tuple{Int,Int}
    goal::Tuple{Int,Int}
    size::Int
    reward::Float64
    done::Bool
end

GridWorldEnv(; size=5) = GridWorldEnv((1,1), (size,size), size, 0.0, false)

# Required RLBase interface
RLBase.state(env::GridWorldEnv) = env.pos
RLBase.state_space(env::GridWorldEnv) = [(x, y) for x in 1:env.size, y in 1:env.size]
RLBase.action_space(env::GridWorldEnv) = Base.OneTo(4)  # up, down, left, right
RLBase.reward(env::GridWorldEnv) = env.reward
RLBase.is_terminated(env::GridWorldEnv) = env.done

function RLBase.reset!(env::GridWorldEnv)
    env.pos = (1, 1)
    env.reward = 0.0
    env.done = false
    nothing
end

function RLBase.act!(env::GridWorldEnv, action::Int)
    dx, dy = [(0,1), (0,-1), (-1,0), (1,0)][action]
    x = clamp(env.pos[1] + dx, 1, env.size)
    y = clamp(env.pos[2] + dy, 1, env.size)
    env.pos = (x, y)

    if env.pos == env.goal
        env.reward = 1.0
        env.done = true
    else
        env.reward = -0.01
    end
end
```

## Shared Setup for the Agents

```julia
using ReinforcementLearning, Lux, Zygote, Optimisers, Random, Statistics
using Lux: Chain, Dense   # ReinforcementLearning re-exports some layer names too

const rng = Xoshiro(0)
env = CartPoleEnv(; rng)                       # Float64 states, actions 1:2, 200 steps at most
ns, na = length(state(env)), length(action_space(env))

mlp(nout; act=relu) = Chain(Dense(ns => 64, act), Dense(64 => 64, act), Dense(64 => nout))
init(net) = Lux.f64(Lux.setup(rng, net))       # Lux initialises Float32; f64 converts parameters and states

"Total reward of one episode under `policy(state) -> action`."
function rollout!(env, policy)
    reset!(env)
    total = 0.0
    while !is_terminated(env)
        act!(env, policy(copy(state(env))))
        total += reward(env)
    end
    return total
end
```

## DQN and Double DQN

Experience replay, a target network and an exploration schedule. After 30,000 steps the greedy policy holds the pole for all 200 steps
(a random policy: about 20).

```julia
function train_dqn!(env; steps=30_000, capacity=10_000, batch=64, γ=0.99, sync=250, warmup=1_000, double=true)
    net = mlp(na)
    ps, st = init(net)
    q(p, s) = first(net(s, p, st))
    target, opt = deepcopy(ps), Optimisers.setup(Adam(5e-4), ps)

    # Replay buffer: a ring of columns
    S, S′ = zeros(ns, capacity), zeros(ns, capacity)
    A, R, D = zeros(Int, capacity), zeros(capacity), zeros(capacity)

    reset!(env)
    for t in 1:steps
        s = copy(state(env))                   # state(env) is mutated in place: copy it
        ϵ = max(0.05, 1 - t / 10_000)
        a = rand(rng) < ϵ ? rand(rng, 1:na) : argmax(q(ps, s))
        act!(env, a)
        i = mod1(t, capacity)
        S[:, i], A[i], R[i], S′[:, i], D[i] = s, a, reward(env), state(env), is_terminated(env)
        is_terminated(env) && reset!(env)
        t < warmup && continue

        idx = rand(rng, 1:min(t, capacity), batch)
        next = q(target, S′[:, idx])
        # Double DQN: the online network picks the action, the target network rates it
        best = argmax(double ? q(ps, S′[:, idx]) : next; dims=1)
        y = R[idx] .+ γ .* (1 .- D[idx]) .* next[vec(best)]
        at = CartesianIndex.(A[idx], 1:batch)
        grad = only(Zygote.gradient(p -> mean(abs2, q(p, S[:, idx])[at] .- y), ps))
        opt, ps = Optimisers.update(opt, ps, grad)
        t % sync == 0 && (target = deepcopy(ps))
    end
    return s -> argmax(q(ps, s))
end

greedy = train_dqn!(env)
score = mean(rollout!(env, greedy) for _ in 1:20)
random_score = mean(rollout!(env, _ -> rand(rng, 1:na)) for _ in 1:20)
@assert score > 5 * random_score               # a random policy lasts about 20 steps
```

## PPO

Clipped policy gradient with generalised advantage estimates. `CartPoleEnv` ends an episode at 200 steps and reports that as a terminal
state; for an environment that separates time limits from failures, keep bootstrapping from `V` at a time limit.

```julia
"Generalised advantage estimates. `V` has one more entry than `r`: the value after the last step."
function gae(r, V, done; γ=0.99, λ=0.95)
    adv, acc = similar(r), 0.0
    for t in reverse(eachindex(r))
        δ = r[t] + γ * (1 - done[t]) * V[t + 1] - V[t]
        acc = adv[t] = δ + γ * λ * (1 - done[t]) * acc
    end
    return adv
end

function train_ppo!(env; iterations=30, horizon=2048, epochs=10, batch=64, clip=0.2, entropy_weight=0.01)
    net = (actor=mlp(na; act=tanh), critic=mlp(1; act=tanh))
    (pa, sa), (pc, sc) = init(net.actor), init(net.critic)
    logπ(p, s) = logsoftmax(first(net.actor(s, p.actor, sa)); dims=1)
    value(p, s) = vec(first(net.critic(s, p.critic, sc)))
    ps = (actor=pa, critic=pc)
    opt = Optimisers.setup(OptimiserChain(ClipNorm(0.5), Adam(3e-4)), ps)

    reset!(env)
    for _ in 1:iterations
        S, A, R, D, L = zeros(ns, horizon + 1), zeros(Int, horizon), zeros(horizon), zeros(horizon), zeros(horizon)
        for t in 1:horizon                     # collect on-policy data
            S[:, t] = state(env)
            lp = logπ(ps, S[:, t:t])[:, 1]
            A[t] = something(findfirst(cumsum(exp.(lp)) .>= rand(rng)), na)
            act!(env, A[t])
            L[t], R[t], D[t] = lp[A[t]], reward(env), is_terminated(env)
            is_terminated(env) && reset!(env)
        end
        S[:, end] = state(env)
        V = value(ps, S)
        adv = gae(R, V, D)
        returns = adv .+ V[1:horizon]
        adv = (adv .- mean(adv)) ./ (std(adv) + 1e-8)

        for _ in 1:epochs, idx in Iterators.partition(randperm(rng, horizon), batch)
            at = CartesianIndex.(A[idx], eachindex(idx))
            grad = only(Zygote.gradient(ps) do p
                lp = logπ(p, S[:, idx])
                ratio = exp.(lp[at] .- L[idx])
                policy = -mean(min.(ratio .* adv[idx], clamp.(ratio, 1 - clip, 1 + clip) .* adv[idx]))
                entropy = -mean(sum(exp.(lp) .* lp; dims=1))
                policy + 0.5 * mean(abs2, value(p, S[:, idx]) .- returns[idx]) - entropy_weight * entropy
            end)
            opt, ps = Optimisers.update(opt, ps, grad)
        end
    end
    return s -> argmax(logπ(ps, reshape(s, :, 1))[:, 1])
end

ppo_policy = train_ppo!(env)
@assert mean(rollout!(env, ppo_policy) for _ in 1:20) > 5 * random_score
```

Variants:

- **A2C** is this loop with `epochs=1`, one batch per rollout and the plain loss `-mean(lp[at] .* adv)`; run several environments side by side to decorrelate the data.
- **Continuous actions** (`PendulumEnv(; continuous=true)`): let the actor return the mean, add a trainable `logσ`, sample `a = μ + exp(logσ) * randn(rng)`, and store `a` with its Gaussian log density, which replaces `lp[at]`. The entropy becomes `sum(logσ)` plus a constant. Step with `act!(env, clamp(a, -2, 2))`: the environment rejects an action outside its range. Advantages, clipping and the value loss are unchanged.
- **DDPG** adds a critic `Q(s, a)` to the DQN loop, trains the actor with `-mean(Q(s, actor(s)))`, explores with action noise (clamp the noisy action to the range), and moves both targets slowly: `target = (1 - ρ) * target + ρ * online` with `ρ = 0.005`.

## CommonRLInterface.jl Wrapper

Use CommonRLInterface for cross-library compatibility:

```julia
import CommonRLInterface   # `using` would clash with the AbstractEnv of ReinforcementLearning.jl

# Complete minimal environment: 1-D walk from cell 1 to the goal cell
mutable struct MyEnv <: CommonRLInterface.AbstractEnv
    pos::Int
    goal::Int
    done::Bool
end
MyEnv(; goal=5) = MyEnv(1, goal, false)

CommonRLInterface.reset!(env::MyEnv) = (env.pos = 1; env.done = false; nothing)
CommonRLInterface.actions(env::MyEnv) = (-1, 1)    # step left / right
CommonRLInterface.observe(env::MyEnv) = env.pos
function CommonRLInterface.act!(env::MyEnv, a)
    env.pos = clamp(env.pos + a, 1, env.goal)
    env.done = env.pos == env.goal
    return env.done ? 1.0 : -0.01                   # reward
end
CommonRLInterface.terminated(env::MyEnv) = env.done
```

## Training Hooks

`run(policy, env, stop_condition, hook)` drives any `AbstractPolicy`. Combine hooks with `+`.

```julia
hook = TotalRewardPerEpisode(; is_display_on_exit=false) + StepsPerEpisode()
run(RandomPolicy(action_space(env)), env, StopAfterNEpisodes(10), hook)

# A custom hook overloads push! for the stages it needs
mutable struct BestReward <: AbstractHook
    best::Float64
    current::Float64
end
BestReward() = BestReward(-Inf, 0.0)
Base.push!(h::BestReward, ::PostActStage, policy::AbstractPolicy, env::AbstractEnv) = (h.current += reward(env))
Base.push!(h::BestReward, ::PostEpisodeStage, policy::AbstractPolicy, env::AbstractEnv) = (h.best = max(h.best, h.current); h.current = 0.0)

best = BestReward()
run(RandomPolicy(action_space(env)), env, StopAfterNEpisodes(10), best)
@assert best.best > 0
```

## Reward Shaping

| Strategy | Description | When to Use |
|----------|-------------|-------------|
| Sparse | Reward only at goal | Simple tasks, avoids bias |
| Dense | Continuous feedback | Speeds learning on hard tasks |
| Potential-based | Shaped = R + gamma * phi(s') - phi(s) | Preserves optimal policy |
| Curiosity-driven | Intrinsic reward for novel states | Sparse-reward exploration |

## Checklist

- [ ] Implement full `RLBase` interface for custom environments
- [ ] Start with DQN for discrete actions, DDPG for continuous
- [ ] Use PPO as the default policy gradient method
- [ ] Set up experience replay with sufficient capacity
- [ ] Add epsilon decay schedule for exploration
- [ ] Track the reward per episode, and evaluate the greedy policy separately
- [ ] Use `CommonRLInterface.jl` for framework-agnostic environments
- [ ] Save the best parameters during training (`jldsave` from JLD2)
