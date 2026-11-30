import pandas as pd
import matplotlib.pyplot as plt


# Plot processed data
def plot_processed_list(
    processed: list[pd.DataFrame],
    custom_labels: list[str] | None = None,
    title: str | None = None,
) -> None:
    if custom_labels is None:
        labels_to_use = [str(df.columns[0]) for df in processed]
    else:
        if len(processed) != len(custom_labels):
            raise ValueError(
                "Length of 'processed' and 'custom_labels' must match "
                f"({len(processed)} != {len(custom_labels)})."
            )
        labels_to_use = custom_labels

    fig, axes = plt.subplots(
        nrows=2, ncols=3, figsize=(15, 8), constrained_layout=True, sharex=True
    )
    for df, label in zip(processed, labels_to_use):
        axes[0, 0].plot(
            df[df.columns[0]],
            label=label,
        )
        axes[0, 1].plot(df["Price Change"])
        axes[0, 2].plot(df["Price Level"])
        axes[1, 0].plot(df["Volatility"])
        axes[1, 1].plot(df["Signal"])
        axes[1, 2].plot(df["Fictitious P&L"])

    axes[0, 0].set_ylabel("Price")
    axes[0, 1].set_ylabel("Price Change")
    axes[0, 2].set_ylabel("Price Level")
    axes[1, 0].set_ylabel("Volatility")
    axes[1, 1].set_ylabel("Signal")
    axes[1, 2].set_ylabel("Fictitious P&L")

    # Extract handles and labels from the first subplot
    handles, labels = axes[0, 0].get_legend_handles_labels()
    # Place a single legend outside the grid
    fig.legend(handles, labels, loc="outside upper right")

    if title is None:
        fig.suptitle("Data Display", fontsize=14)
    else:
        fig.suptitle(title, fontsize=14)

    plt.show()
