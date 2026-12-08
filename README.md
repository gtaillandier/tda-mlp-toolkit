# TDA Selector

Small Python toolkit to select diverse structures from atomistic trajectories for MLIP data reduction.

## Workflow

![Workflow from AIMD geometries through TDA fingerprints and geometry-only coreset selection to DFT-labelled MLIP training and MD validation](docs/images/tda-mlp-toolkit-workflow.png)

TDA fingerprints and coreset selection use atomic structures only. Reference DFT labels are associated with the selected configurations afterward for MLIP training. The trained potential is then assessed with molecular dynamics.

## Quick run

```bash
python tda_selector.py sample_traj.xyz --n-select 10 --output-dir run_baseline
```

## Docs

- Tutorial: docs/tutorial.md
- Feature quickstart: specs/001-baseline-selector/quickstart.md
- CLI contract: specs/001-baseline-selector/contracts/cli-contract.md
- Python API contract: specs/001-baseline-selector/contracts/python-api-contract.md
