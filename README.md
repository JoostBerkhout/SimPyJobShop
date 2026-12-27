# SimPyJobShop

[![Tests](https://github.com/JoostBerkhout/SimPyJobShop/actions/workflows/tests.yml/badge.svg)](https://github.com/JoostBerkhout/SimPyJobShop/actions/workflows/tests.yml)

SimPyJobShop solves stochastic scheduling problems by combining constraint programming ([PyJobShop](https://github.com/PyJobShop/PyJobShop) with OR-Tools CP-SAT) and simulation.

It is research software in an early (alpha) stage, and its interface may still change. It accompanies the paper [Dynamic Simheuristics for Stochastic Scheduling Problems](https://3449182.fs1.hubspotusercontent-na1.net/hubfs/3449182/2026%20WSC%20Stamped%20Papers/26WSC-inv199.pdf) (Winter Simulation Conference 2026).

## From PyJobShop to SimPyJobShop

You model a problem exactly as in [PyJobShop](https://pyjobshop.org), with a `RandomModel` instead of a `Model`. Many parameters can then be random variables, for example `model.add_mode(task, machine, Poisson(3))` for a random duration. The [docs](https://joostberkhout.github.io/SimPyJobShop/getting-started/from-pyjobshop/) show PyJobShop's simple example next to its SimPyJobShop version.

## Installation

SimPyJobShop needs Python 3.10, 3.11 or 3.12.

```bash
pip install simpyjobshop
```

To get the latest development version, install from GitHub with `pip install git+https://github.com/JoostBerkhout/SimPyJobShop`.

## Example

Three jobs have to be done on two machines before time 4. One job takes a random amount of time. The simheuristic plans with the 0.7-quantile of that duration and simulates each new best plan 100 times.

```python
from simpyjobshop import Poisson, RandomModel
from simpyjobshop.simheuristics import (
    StandardSimheuristic,
    StandardSimheuristicConfig,
)

# Three jobs with one task each, due at time 4, and two machines.
model = RandomModel()
tasks = [model.add_task(model.add_job(due_date=4)) for _ in range(3)]
machines = [model.add_machine() for _ in range(2)]

for machine in machines:
    model.add_mode(tasks[0], machine, 1)
    model.add_mode(tasks[1], machine, Poisson(2))  # random duration
    model.add_mode(tasks[2], machine, 3)

model.set_objective(weight_makespan=1, weight_total_tardiness=10)
config = StandardSimheuristicConfig(det_repr=0.7, num_sims=100)
elite = StandardSimheuristic(config=config).run(random_model=model)
print(elite.simulator.results.mean)  # mean simulated objective, about 6
```

The [simple example tutorial](https://joostberkhout.github.io/SimPyJobShop/examples/simple_example/) walks through this model step by step and plots the schedules.

## Links

- [Documentation](https://joostberkhout.github.io/SimPyJobShop/)
- [The WSC 2026 paper](https://3449182.fs1.hubspotusercontent-na1.net/hubfs/3449182/2026%20WSC%20Stamped%20Papers/26WSC-inv199.pdf)
- [POCSimPyJobShop](https://github.com/JoostBerkhout/POCSimPyJobShop), the proof-of-concept code behind the paper's experiments

## Roadmap

- Support for PyJobShop 0.0.8 and later ([#22](https://github.com/JoostBerkhout/SimPyJobShop/issues/22))
- Faster solution exclusion, also on machines with few cores ([#26](https://github.com/JoostBerkhout/SimPyJobShop/issues/26))
- More documentation: a tutorial on the dynamic simheuristic, how-to guides
  for choosing a simheuristic and modelling random processing times, and
  pages that explain the ideas behind simheuristics ([#9](https://github.com/JoostBerkhout/SimPyJobShop/issues/9),
  [#10](https://github.com/JoostBerkhout/SimPyJobShop/issues/10), [#11](https://github.com/JoostBerkhout/SimPyJobShop/issues/11))

## Citation

If you use SimPyJobShop in your research, please cite the paper. On the repository page on GitHub, click "Cite this repository" in the About section on the right for the reference in APA or BibTeX.

## License

SimPyJobShop is released under the [MIT License](LICENSE).
