# From PyJobShop to SimPyJobShop

A SimPyJobShop model is a PyJobShop model built with a `RandomModel`.
`RandomModel` is a subclass of PyJobShop's `Model`, so you can take any
[PyJobShop example](https://pyjobshop.org) and make two changes. Build a
`RandomModel` instead of a `Model`, and make some parameters random.

## An example

PyJobShop's
[simple example](https://pyjobshop.org/stable/examples/simple_example.html)
has four jobs with two tasks each, and two machines. In PyJobShop's terms, a
job groups tasks, a task is a piece of work to schedule, and a machine
processes one task at a time. A mode states on which machine a task can run
and how long it then takes. This is the model in PyJobShop:

```python
from pyjobshop import Model

model = Model()
jobs = [model.add_job() for _ in range(4)]
tasks = [[model.add_task(job=job) for _ in range(2)] for job in jobs]
machines = [model.add_machine() for _ in range(2)]

for job in range(len(jobs)):
    for task in tasks[job]:
        for machine in machines:
            duration = job + 1
            model.add_mode(task, machine, duration)
```

The same model in SimPyJobShop, where each duration follows a Poisson
distribution with the original duration as its mean:

```python
from simpyjobshop import Poisson, RandomModel

model = RandomModel()
jobs = [model.add_job() for _ in range(4)]
tasks = [[model.add_task(job=job) for _ in range(2)] for job in jobs]
machines = [model.add_machine() for _ in range(2)]

for job in range(len(jobs)):
    for task_idx, task in enumerate(tasks[job]):
        for machine in machines:
            duration = Poisson(job + 1, seed=2 * job + task_idx)
            model.add_mode(task, machine, duration)
```

Each task gets its own seed, so the durations of different tasks are
independent (see [random variables](#random-variables) below). A
simheuristic then optimizes the model and simulates the schedules it finds:

```python
from simpyjobshop.simheuristics import (
    StandardSimheuristic,
    StandardSimheuristicConfig,
)

config = StandardSimheuristicConfig(num_sims=100)
elite = StandardSimheuristic(config=config).run(random_model=model)
print(elite.simulator.results.mean)  # mean simulated makespan
```

## How random parameters get their values

A random parameter starts with its mean, cast to an integer, as its value.
`Poisson(4)` thus gives a duration of 4, and `Poisson(2.6)` a duration of 2.

To optimize, a simheuristic replaces these values by means or quantiles,
which gives a deterministic version of the problem. To simulate a schedule,
the `Simulator` replaces them by samples.

## Parameters that can be random

- `add_job`: `weight`, `release_date`, `deadline` and `due_date`
- `add_task`: `earliest_start`, `latest_start`, `earliest_end`,
  `latest_end` and `optional`
- `add_machine`: the start and end of each of its `breaks`
- `add_renewable` and `add_non_renewable`: `capacity` and `breaks`
- `add_mode`: `duration` and `demands`
- `add_start_before_start`, `add_start_before_end`, `add_end_before_start`
  and `add_end_before_end`: `delay`
- `add_setup_time`: `duration`

## Random variables

All random variables are discrete, because CP-SAT works with integers:

- `Poisson(lam, loc=0, seed=0)`: a Poisson distribution with rate `lam`,
  shifted by `loc`, so its mean is `lam + loc`.
- `Bernoulli(p, seed=0)`: 1 with probability `p`, and 0 otherwise.
- `CustomRV(values, probs, seed=0)`: one of the integers in `values`, with
  the probabilities in `probs`.

Each random variable has its own random number generator, started from its
`seed`. Give every random variable in a model its own seed. Two variables
with the same seed are not independent. Two `Poisson(2)` variables with the
default seed 0 give exactly the same sample in every scenario, and variables
with different distributions but the same seed are all high or all low
together.

## Random parameters can make a scenario infeasible

A sample can conflict with a hard constraint. A release date that is
sampled after the job's deadline, for example, leaves no feasible schedule
in that scenario. The simulation results currently leave such scenarios out
of the mean and the other statistics, and only count them in
`num_infeasible`. A schedule that often fails can therefore look better than
it is. Issue
[#34](https://github.com/JoostBerkhout/SimPyJobShop/issues/34) works on
counting these scenarios against the schedule.

Until then, put randomness next to soft constraints where you can. A due
date with a tardiness weight in the objective never makes a scenario
infeasible; a deadline, a latest start or end, or a capacity can. In `SAA`,
one infeasible scenario makes the whole model infeasible.
