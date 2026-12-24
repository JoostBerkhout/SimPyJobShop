# SimPyJobShop

[![Tests](https://github.com/JoostBerkhout/SimPyJobShop/actions/workflows/tests.yml/badge.svg)](https://github.com/JoostBerkhout/SimPyJobShop/actions/workflows/tests.yml)

SimPyJobShop solves stochastic scheduling problems by combining constraint programming ([PyJobShop](https://github.com/PyJobShop/PyJobShop) with OR-Tools CP-SAT) and simulation.

It is research software in an early (alpha) stage, and its interface may still change. It accompanies the paper [Dynamic Simheuristics for Stochastic Scheduling Problems](https://3449182.fs1.hubspotusercontent-na1.net/hubfs/3449182/2026%20WSC%20Stamped%20Papers/26WSC-inv199.pdf) (Winter Simulation Conference 2026).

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

The [simple example tutorial](https://joostberkhout.github.io/SimPyJobShop/tutorials/simple_example/) walks through this model step by step and plots the schedules.

## Links

- [Documentation](https://joostberkhout.github.io/SimPyJobShop/)
- [The WSC 2026 paper](https://3449182.fs1.hubspotusercontent-na1.net/hubfs/3449182/2026%20WSC%20Stamped%20Papers/26WSC-inv199.pdf)
- [POCSimPyJobShop](https://github.com/JoostBerkhout/POCSimPyJobShop), the proof-of-concept code behind the paper's experiments

## Citation

If you use SimPyJobShop in your research, please cite the paper. GitHub's "Cite this repository" button gives the reference in APA and BibTeX, based on [`CITATION.cff`](CITATION.cff).

## License

SimPyJobShop is released under the [MIT License](LICENSE).
