# hGAIL Research Status

Date: 23 December 2026

## 1. Project

Dynamic Bird's-Eye View Enhanced Hierarchical Generative
Adversarial Imitation Learning for Autonomous Urban Driving.

Baseline repository:
https://github.com/gustavokcouto/hgail

Planned extension:
Semantic MoSeg integration for mixed-traffic autonomous driving.

## 2. Environment

- CARLA: 0.9.16
- Map: Town01
- GPU: NVIDIA L40S
- Python: 3.12.3
- PyTorch: 2.12.0+cu130

## 3. Expert Dataset

- Routes: 10
- Successful routes: 10
- Samples: 20,884
- Storage: approximately 3.4 GB
- Dataset directory: gail_experts/

## 4. CGAN Pretraining

- Completed in approximately 12.67 minutes.
- Generator checkpoint: generator_2.pth
- Generator input: three RGB camera images,
  command and trajectory.
- Generator output: three-channel BEV.

## 5. hGAIL Training

- Training updates: 8
- Total transitions: 16,384
- PPO optimizer steps per update: 160
- GAIL discriminator training completed.
- Final checkpoint:
  outputs/checkpoint_backups/hgail_16384_update8.pth

This is an integration and smoke-training milestone,
not a reproduction of the paper's reported performance.

## 6. Live Evaluation

- Map: Town01
- Route: 0
- Evaluation: unsuccessful
- Observed terminal conditions: collision and lateral deviation.
- Further policy and observation diagnostics required.

## 7. CGAN Validation

Live validation:
outputs/live_gan_validation/route0_20261222_150401/

- Captured frames: 56
- Files: 341

Live channel MAE:
- Road: 22.04
- Route: 10.58
- Lane: 12.09

Expert dataset channel MAE:
- Road: 10.00
- Route: 4.05
- Lane: 2.99

Live reconstruction error is higher than expert reconstruction error.

## 8. Conditioning Investigation

Trajectory perturbation experiments indicate greater
generator output sensitivity to trajectory than command
for the tested frames.

This does not establish correct semantic conditioning
or prove that trajectory scaling is wrong.

## 9. Camera Distribution Investigation

Expert and live camera distributions were compared.

Observed differences:
- Central live camera has lower mean luminance.
- Right live camera has lower mean luminance.
- Left live camera has relatively similar mean luminance.
- Live rollout has lower between-frame luminance variation.

These differences do not establish weather as the cause.

## 10. Weather Investigation

The original committed environment implementation
has WeatherHandler initialization, reset, tick and
clean calls commented out.

The requested dynamic_1.0 configuration therefore
was not applied through that handler.

Actual historical collection weather is unknown.

## 11. Current Research Limitations

- Baseline policy has not completed the tested route.
- CGAN live reconstruction degrades during difficult turns.
- Historical weather metadata is unavailable.
- Camera distribution differences need further investigation.
- Current training duration is insufficient to claim
  reproduction of the paper's reported performance.

## 12. Next Research Steps

1. Investigate CGAN reconstruction errors during turns.
2. Examine camera and BEV temporal alignment.
3. Improve baseline hGAIL evaluation.
4. Conduct controlled experiments with documented weather.
5. Integrate Semantic MoSeg.
6. Evaluate in mixed Indian traffic scenarios.

## 13. Preserved Checkpoints

CGAN:
saved_models/fake_birdview/generator_2.pth

hGAIL:
outputs/checkpoint_backups/hgail_16384_update8.pth

Integrity checks:
project_backup/CHECKSUMS.txt
