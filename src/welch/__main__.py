"""Erlaubt `python -m welch` als Kurzform für `python -m welch.run_analysis`."""

from .run_analysis import main

if __name__ == "__main__":
    main()
