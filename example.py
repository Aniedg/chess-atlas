"""Run the C++ and NumPy pipeline on three illustrative continuations."""

import subprocess
from pathlib import Path

import numpy as np

from model import rank

OPENING = "e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O Be7 Re1 b5 Bb3 d6 c3 O-O"
LINES = ["h3 Nb8 d4 Nbd7", "d4 Bg4 Be3 Qd7", "h3 Na5 Bc2 c5"]


def main():
    games = "".join(f"0 {OPENING} {line}\n" for line in LINES)
    binary = Path(__file__).resolve().with_name("extract")
    output = subprocess.check_output([binary], input=games.encode())
    profiles = np.frombuffer(output, dtype=np.float32).reshape(len(LINES), 1, 3, 785)
    colours = np.zeros((len(LINES), 1), dtype=int)
    for line, (nearest,) in zip(LINES, rank(profiles, colours, k=1)):
        print(f"{line:22} nearest continuation: {LINES[nearest]}")


if __name__ == "__main__":
    main()
