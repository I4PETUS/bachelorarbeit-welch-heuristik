"""Erlaubt `python -m data_pipeline` als Kurzform für `python -m data_pipeline.run_acquisition`."""

from .run_acquisition import main

if __name__ == "__main__":
    main()
