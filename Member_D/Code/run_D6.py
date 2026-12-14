from src.D6_model_evaluation import (
    ROOT,
    DATA,
    SOURCE,
    M,
    R,
    digest,
    save,
    validate,
    evaluate,
    check,
)
from src.D6_error_analysis import analyse


def main():
    files = [
        DATA,
        SOURCE,
        *M.glob("D5*"),
        *R.glob("D[1-5]*.*"),
        *list((R / "grid_search").glob("*.*")),
    ]
    before = {f: digest(f) for f in files}
    t, x, meta = validate()
    analyse(t, evaluate(t, x, meta))
    from src.D6_visualization import draw
    from src.D6_report import report

    draw()
    report()
    after = {f: digest(f) for f in files}
    check(before == after, "Input changed")
    save(
        "input_hashes",
        [
            dict(file=f.name, before=h, after=after[f], unchanged=True)
            for f, h in before.items()
        ],
    )
    print("D6 Provisional", len(t), len(x))


if __name__ == "__main__":
    main()
