# Incorporating Quality of Life in Climate Adaptation Planning via Reinforcement Learning

and

# Climate Adaptation with Reinforcement Learning: Economic vs. Quality of Life Adaptation Pathways

This repository contains code, configuration and analysis used to study long-term, climate-resilient transport planning under direct and indirect flood impacts using reinforcement learning (MAAT framework).

Table of contents
- [Overview](#overview)
- [Repository structure](#repository-structure)
- [Requirements & Installation](#requirements--installation)
- [Quick start](#quick-start)
- [Notebooks & Analysis](#notebooks--analysis)
- [Running experiments](#running-experiments)
- [License and authors](#license-and-authors)

## Overview

This project implements environment models, impacts, and reinforcement-learning components to study how transport systems respond to flood hazards over long horizons. It includes:

- The MAAT environment and modules (`maat/`) for actions, world dynamics, impacts, transport and rendering.
- Example analysis notebooks and experiment configs under `analysis/` (including IJCAI analyses).
- External performance-critical code in `external_packages/` (C/Cython components).
- Example reinforcement learning scripts and HPC test in `reinforcement_learning/`.

The repository is intended for researchers and practitioners who want to reproduce experiments, adapt the environment, or develop new RL agents for transport resilience problems.

## Repository structure

- `maat/` — core environment implementation (Python modules)
- `analysis/` — Jupyter notebooks and analysis pipelines (e.g. `analysis/AIS2025/`)
- `external_packages/` — third-party or locally-built C/Cython extensions
- `reinforcement_learning/` — example training scripts and HPC configs
- `requirements/` — environment specification files

## Requirements & Installation

Prerequisites

- A working Python 3.11+ installation
- Micromamba (recommended) or another environment manager
- Build tools for C extensions (`gcc`, `make`, Python headers)

The Makefile for installation can be found in `Makefile`.


## Quick start

Open the analysis notebooks

```bash
conda activate maat-env
jupyter lab   # or jupyter notebook
# then open files under analysis/IJCAI/
```

Run an example experiment (HPC test harness)

```bash
micromamba activate maat
python reinforcement_learning/hpc_qol/overall_script.py --config reinforcement_learning/configs/qol_rcp45_IndreBy_0.5.yaml
```

Adjust the command-line arguments and configuration files in `reinforcement_learning/configs/` to run different experiments.

## Notebooks & Analysis

- `analysis/AIS2025` — contains all the scripts pertaining to "Incorporating Quality of Life in Climate Adaptation Planning via Reinforcement Learning"
- `analysis/EurIPS2025` — contains all the scripts pertaining to "Climate Adaptation with Reinforcement Learning: Economic vs. Quality of Life Adaptation Pathways"

These notebooks expect paths and configuration variables to be set in their top cells. Open them in Jupyter and run the cells sequentially.

## Running experiments

- Config files for experiments live in `reinforcement_learning/configs/`.
- Use the provided scripts (`reinforcement_learning/hpc_qol/overall_script.py`) as examples for running training and evaluation on a single machine or an HPC cluster.
- Outputs such as trained models, logs and plots are written by the scripts to directories configured in the YAML files.

## License and authors

This project includes a `LICENSE` file at the repository root.

Primary authors and contributors are listed in `AUTHORS.md`.

## Contact & Citation

If you use this work in research, please cite the related paper or contact the authors via the details in `AUTHORS.md`.

```
@misc{costa2025incorporatingqualitylifeclimate,
      title={Incorporating Quality of Life in Climate Adaptation Planning via Reinforcement Learning}, 
      author={Miguel Costa and Arthur Vandervoort and Martin Drews and Karyn Morrissey and Francisco C. Pereira},
      year={2025},
      eprint={2511.03238},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2511.03238}, 
}
@misc{costa2025climateadaptationreinforcementlearning,
      title={Climate Adaptation with Reinforcement Learning: Economic vs. Quality of Life Adaptation Pathways}, 
      author={Miguel Costa and Arthur Vandervoort and Martin Drews and Karyn Morrissey and Francisco C. Pereira},
      year={2025},
      eprint={2511.03243},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2511.03243}, 
}
```


