# PedROAM scripts

Use [run_baselines.py](run_baselines.py) for batch runs. See the [setup instructions](../README.md) and [中文使用指南](../docs/BASELINE_USAGE_ZH.md) for input formats, CLI examples and metric definitions.

| Stage | Implementation |
|---|---|
| Run both models on a 180 s sample | [run_baseline_example.sh](run_baseline_example.sh) |
| IMU orientation | [attitude_6d.py](attitude_6d.py) |
| RoNIN velocity prediction and integration | [ronin_pedroam_6d.py](ronin_pedroam_6d.py) |
| TLIO displacement updates and EKF | [tlio_pedroam.py](tlio_pedroam.py) |
| Filter uncertainty in the local frame | [export_tlio_uncertainty.py](export_tlio_uncertainty.py) |
| Reference quality and interval selection | [audit_reference.py](audit_reference.py), [reference_quality.py](reference_quality.py) |
| Initial alignment and metrics | [trajectory_alignment.py](trajectory_alignment.py), [evaluate_initial_alignment.py](evaluate_initial_alignment.py) |
| Optional verification and reporting | [summarize_ronin_6d.py](summarize_ronin_6d.py), [summarize_tlio_baseline.py](summarize_tlio_baseline.py) |

## Tests

Run the adapter tests from the repository root. They use synthetic inputs and do not require PedROAM or model weights.

```bash
python -B -m unittest discover -s scripts -p 'test_*.py' -v
```

Run the upstream TLIO tests separately from `TLIO-master/src/`.

```bash
python -B -m unittest tracker.tests.test_state network.tests.test_covariance_parametrization
```

The legacy covariance assertions can fail on tensor shape mismatches. Broad discovery also imports a missing transformer module. These tests are separate from the PedROAM adapter checks.
