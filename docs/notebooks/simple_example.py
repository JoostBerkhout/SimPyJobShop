import marimo

__generated_with = "0.17.8"
app = marimo.App(
    width="medium",
    app_title="Simple Example",
    auto_download=["html"],
)


@app.cell
def _():
    return


@app.cell
def _():
    from simpyjobshop import CustomRV, RandomModel, Simulator

    rand_model = RandomModel()

    job = rand_model.add_job()
    machine = rand_model.add_machine()
    task = rand_model.add_task(job=job)

    rv_duration = CustomRV([0, 3], [0.5, 0.5])
    rand_model.add_mode(task, machine, rv_duration)

    result = rand_model.solve(display=False)

    # Simulate solution
    print("Hoi!")
    sim = Simulator(rand_model, result.best)
    import time

    start_time = time.time()
    sim.simulate(20)
    end_time = time.time()
    print(f"Simulation time: {end_time - start_time} seconds")
    print(sim.results.summary())
    sim.results.plot_histogram()
    print("Hoi!")
    return


@app.cell
def _():
    import matplotlib.pyplot as plt

    plt.plot([1, 2, 3])
    plt.show()
    return


if __name__ == "__main__":
    app.run()
