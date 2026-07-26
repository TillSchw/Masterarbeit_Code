import matplotlib.pyplot as plt


def plot_histories(histories, selected_metrics):

    plt.figure(figsize=(12, 6))

    for history in histories:

        epochs = history["epochs"]

        for metric in selected_metrics:

            if metric not in history["metrics"]:
                continue

            plt.plot(
                epochs,
                history["metrics"][metric],
                linewidth=2,
                label=f'{history["name"]} - {metric}'
            )

    plt.xlabel("Epoch")
    plt.ylabel("Value")
    plt.title("Training History")
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    plt.show()