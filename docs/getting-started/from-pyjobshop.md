# From PyJobShop to SimPyJobShop

A SimPyJobShop model is a PyJobShop model built with a `RandomModel`.
`RandomModel` is a subclass of PyJobShop's `Model`, so you can follow any
[PyJobShop example](https://pyjobshop.org) and write `RandomModel()` where it
says `Model()`. The only addition is that parameters can be random:

```python
from simpyjobshop import Poisson, RandomModel

model = RandomModel()
machine = model.add_machine()
job = model.add_job(due_date=6)
task = model.add_task(job)
model.add_mode(task, machine, duration=Poisson(4, seed=1))
```

A random parameter starts with its mean, cast to an integer, as its value.
`Poisson(4)` thus gives a duration of 4, and `Poisson(2.6)` a duration of 2.
The simheuristics and the `Simulator` replace these values by quantiles or
samples while they run.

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
