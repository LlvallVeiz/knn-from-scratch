"""Run the full demo:  python examples/demo.py

Equivalent to `python -m knn_lab all`. Captured real output lives in
examples/output.txt and the boundary grid in
examples/decision_boundary.csv.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from knn_lab.cli import main

if __name__ == "__main__":
    os.chdir(os.path.join(os.path.dirname(__file__), ".."))
    sys.exit(main(["all", "--boundary-csv", "examples/decision_boundary.csv"]))
