# DDA-SGD: Near-Optimal Decentralized Stochastic Convex Optimization over Networks

Code, interactive demo and poster for the paper by Nitai Kluger, Amit Attia and Tomer Koren
(Tel Aviv University).

![Poster](poster.png)

## Contents

| Folder | What it is |
|---|---|
| [`dda-sgd/`](dda-sgd/) | The paper's synthetic least-squares experiments: DDA-SGD, D-SGD and DAT-SGD, with archived results and tests. See [`dda-sgd/README.md`](dda-sgd/README.md). |
| [`demo/`](demo/) | A local web demo that runs all three methods on the same network, data and noise and animates them. It imports `dda-sgd/` directly. See [`demo/README.md`](demo/README.md). |
| [`poster.png`](poster.png) | The NeurIPS 2026 poster. |

## Quick start

The demo needs Python 3.9+ and numpy:

```bash
python3 -m venv demo/.venv
demo/.venv/bin/python -m pip install -r demo/requirements.txt
"demo/Start Demo.command"
```

It serves the page at <http://127.0.0.1:8765/>. To reproduce the experiments, follow
[`dda-sgd/README.md`](dda-sgd/README.md).

## License

[MIT](LICENSE).
