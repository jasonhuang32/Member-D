from src.D7_threshold_training import train, inputs, save, check
from src.D7_threshold_analysis import analyse
from src.D7_visualization import draw
from src.D7_report import report


def main():
    before = inputs()
    d, out, a, b = train()
    analyse(d, out, a, b)
    draw(d)
    report()
    after = inputs()
    check(before == after, "Prior files changed")
    save(
        "input_hashes",
        [
            dict(file=f, before=h, after=after[f], unchanged=True)
            for f, h in before.items()
        ],
    )
    print(
        "D7 Provisional:",
        len(d),
        "listings,",
        len(out),
        "test,",
        len(before),
        "prior files unchanged",
    )


if __name__ == "__main__":
    main()
