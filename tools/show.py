"""Print one or more CSV result tables in aligned columns.

    python tools/show.py results/e2_robustness/table_per_group.csv [more.csv ...] [--rows 40]
"""
import sys

import pandas as pd


def main():
    try:                                   # no traceback when the output is piped into head
        import signal
        signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    except (ImportError, AttributeError, ValueError):
        pass
    args = sys.argv[1:]
    rows = 60
    if "--rows" in args:
        i = args.index("--rows")
        rows = int(args[i + 1])
        del args[i:i + 2]
    if not args:
        print(__doc__)
        return 1
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 60)
    pd.set_option("display.max_colwidth", 60)
    for f in args:
        try:
            df = pd.read_csv(f)
        except Exception as e:
            print("== %s: cannot be read (%s)" % (f, e))
            continue
        print("== %s  (%d rows)" % (f, len(df)))
        print(df.head(rows).round(4).to_string(index=False))
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
