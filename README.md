# Near-Optimal Decentralized Stochastic Convex Optimization over Networks

Code, interactive demo and project page for the NeurIPS 2026 paper by Nitai Kluger\*, Amit Attia\*
and Tomer Koren (\* equal contribution).

[Paper (arXiv)](https://arxiv.org/abs/2606.04757) ·
[NeurIPS 2026](https://neurips.cc/virtual/2026/loc/paris/poster/149643) ·
[Project page and demo](https://nitaiklu.github.io/dda-sgd/) ·
[Poster](poster.png)

**DDA-SGD** keeps the centralized $O(1/\sqrt{N})$ rate of decentralized stochastic convex optimization with
up to $\sqrt{\rho}\,N^{3/4}$ workers on a gossip network with spectral gap $\rho$ (previously $\rho\sqrt{N}$),
and a matching lower bound shows this is optimal up to logarithmic factors.

## What is here

| Folder | Contents |
|---|---|
| [`dda-sgd/`](dda-sgd/) | The paper's experiments: DDA-SGD, D-SGD and DAT-SGD on synthetic least squares, with the archived results behind every figure and table. |
| [`demo/`](demo/) | The interactive demo: all three methods on the same network, data and noise, animated. Runs live on your machine, or replays precomputed runs in any browser. |
| [`index.html`](index.html), [`site/`](site/) | The project page (GitHub Pages). |

## Run the demo locally

Needs Python 3.9+ and numpy. From the repository root:

```bash
python3 -m venv demo/.venv && demo/.venv/bin/python -m pip install -r demo/requirements.txt
"demo/Start Demo.command"
```

The page opens at <http://127.0.0.1:8765/>. Press Ctrl-C (or close the Terminal window) to stop.
See [`demo/README.md`](demo/README.md) for the controls and how it works.

## Reproduce the experiments

See [`dda-sgd/README.md`](dda-sgd/README.md).

## Citation

```bibtex
@misc{kluger2026nearoptimaldecentralizedstochasticconvex,
  title         = {Near-Optimal Decentralized Stochastic Convex Optimization over Networks},
  author        = {Nitai Kluger and Amit Attia and Tomer Koren},
  year          = {2026},
  eprint        = {2606.04757},
  archivePrefix = {arXiv},
  primaryClass  = {math.OC},
  url           = {https://arxiv.org/abs/2606.04757}
}
```

## License

[MIT](LICENSE).
