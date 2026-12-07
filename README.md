# Multi-Robot Expansive Planning and Trajectory Evaluation for Tracking and Localization of Marine Life

Kehlani A. Fay, Michael Giordano, Alberto Soto, Christopher M. Clark, Emily Spurgeon, James Anderson, Christopher G. Lowe

*ACM/SIGAPP Symposium on Applied Computing (SAC '23)*, Tallinn, Estonia, pp. 808-815, 2023.
[[Paper](https://doi.org/10.1145/3555776.3577749)] [[Slides (PDF)](docs/SAC2023_slides.pdf)] [[Slides (Google)](https://docs.google.com/presentation/d/1T-2BDdvBwcgFfQvNIiSkEVgcK2PtoIZC/edit?usp=sharing)]

<p align="center">
  <img src="animations/closed_loop_jse_markov.gif" width="48%">
  <img src="animations/closed_loop_ise_markov.gif" width="48%"><br>
  <em>JSE (left) and ISE (right) planners guiding a team of AUVs to track a simulated shark. Coloured trees are the current plans, black lines the AUV paths, cyan the shark path, cyan circles obstacles.</em>
</p>

Multiple AUVs, each carrying a hydrophone, can localize an acoustically tagged shark more accurately than fixed receivers. This repository plans their trajectories with two expansive RRT variants, Independent State Expansion (ISE) and Joint State Expansion (JSE). Both maximize a fitness function that combines a shark motion model learned from tracking data of 22 juvenile white sharks with the AUV formation best suited to trilaterate the shark.

The original C# implementation was lost. This is a Python reconstruction from the paper and slides. Method details, figures compared side by side with the originals, and the choices made where the paper is ambiguous are in [DETAILS.md](DETAILS.md).

## Findings

- JSE runs about 70 % faster than ISE and reaches similar fitness. ISE times out as the team grows beyond about 7 AUVs, while JSE keeps scaling.
- Planning with the shark's actual motion model scores best; a mismatched model lowers fitness.
- Pruning to high-fitness nodes strongly improves both planners.

The reconstruction reproduces these trends. Absolute fitness is lower than in the paper because of the shorter Python planning budget (see [DETAILS.md](DETAILS.md#reconstruction-notes)).

## Repository

| path | contents |
|---|---|
| `sharkplan/data.py` | load shark position fixes, build 1-minute transitions |
| `sharkplan/motion.py` | Markov, constant-velocity and stationary shark motion models |
| `sharkplan/fitness.py` | fitness function (Eqs. 1-4) |
| `sharkplan/planner.py` | expansive planner (Algorithm 1): ISE, JSE and RRT baseline |
| `sharkplan/sim.py` | closed-loop simulator |
| `scripts/` | figure, animation and experiment scripts |
| `figures/`, `animations/`, `results/` | generated outputs |
| `docs/` | SAC '23 slides and original slide plots |

## Usage

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
scripts/get_data.sh                                      # shark data (access required, see below)
.venv/bin/python scripts/make_data_figures.py            # data and motion-model figures
.venv/bin/python scripts/make_planner_figures.py         # planner figures and animations
.venv/bin/python scripts/run_experiments.py all --runs 20
.venv/bin/python scripts/make_result_figures.py
```

**Data.** The shark movement data (CSULB Shark Lab, Carpinteria CA, 2020) is not included. `scripts/get_data.sh` clones it from the private `ciherrera20/WhiteShark-DataExploration` repository, or set `SHARK_DATA=/path/to/data`.

## Citation

```bibtex
@inproceedings{fay2023multirobot,
  title     = {Multi-Robot Expansive Planning and Trajectory Evaluation for Tracking and Localization of Marine Life},
  author    = {Fay, Kehlani A. and Giordano, Michael and Soto, Alberto and Clark, Christopher M. and
               Spurgeon, Emily and Anderson, James and Lowe, Christopher G.},
  booktitle = {Proceedings of the 38th ACM/SIGAPP Symposium on Applied Computing},
  series    = {SAC '23},
  pages     = {808--815},
  year      = {2023},
  publisher = {ACM},
  doi       = {10.1145/3555776.3577749}
}
```

## License

MIT (code). The shark movement data belongs to the CSULB Shark Lab and is not included.
