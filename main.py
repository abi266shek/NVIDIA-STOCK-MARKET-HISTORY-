import matplotlib.pyplot as plt
from config import settings
from .data import download_history
from .features import build_features
from .model import train_baseline

def main():
    print("Downloading NVDA daily history...")
    raw = download_history()
    features = build_features(raw)
    model, metrics, results = train_baseline(features)

    out = settings.OUTPUTS_DIR
    out.mkdir(parents=True, exist_ok=True)
    results.to_csv(out / "test_predictions.csv")
    (out / "metrics.txt").write_text(
        "Chronological holdout metrics (educational baseline)\n" +
        "\n".join(f"{k}: {v:.4f}" for k, v in metrics.items()),
        encoding="utf-8"
    )

    date_col = "Date" if "Date" in raw.columns else raw.columns[0]
    plt.figure(figsize=(11, 5))
    plt.plot(raw[date_col], raw["Close"], label="NVDA Close")
    plt.title("NVIDIA Historical Closing Price")
    plt.xlabel("Date")
    plt.ylabel("Price (USD)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "nvda_history.png", dpi=150)
    plt.close()

    plt.figure(figsize=(11, 5))
    plt.plot(results.index, results["actual_next_close"], label="Actual")
    plt.plot(results.index, results["predicted_next_close"], label="Predicted")
    plt.title("Baseline: Next-Day Close on Holdout Period")
    plt.xlabel("Date")
    plt.ylabel("Price (USD)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "holdout_predictions.png", dpi=150)
    plt.close()

    print("Metrics:", metrics)
    print(f"Outputs saved to: {out}")

if __name__ == "__main__":
    main()
