"""Train the final distilled policy on all cached teacher/DAgger data."""

from src.paths import DATA_DIR
from src.train_distill import train_bc


def main() -> None:
    paths = [
        DATA_DIR / "teacher_d1aug_r0.npz",
        DATA_DIR / "dagger_d1aug_r1.npz",
        DATA_DIR / "dagger_d1aug_r2.npz",
    ]
    paths = [p for p in paths if p.exists()]
    train_bc(
        paths,
        "final",
        kind="cnn",
        epochs=100,
        lr=1e-3,
        batch_size=256,
        seed=0,
        augment=True,
    )


if __name__ == "__main__":
    main()
