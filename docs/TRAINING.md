# Training RetargetingFace

The shared encoder learns which expressions correspond across rigs. Each predictor then learns to recover the controls of one rig. The training procedure below describes the released models. The executable entry points cover inference and weight downloads.

## Construct matched examples

1. Assign each source expression an action, a source variant and a relative strength. Keep variants from the same underlying example together when splitting the data.
2. Estimate peak coefficients independently for FLAME and ARKit using SMIRK and MediaPipe. Scale each vector by the same strength. For example, a strength of 0.6 gives two sets of controls, each at 60% of its own peak.
3. For each rig, render the expressive face and a neutral face with the same identity, camera, crop and lighting. Vary FLAME shape at fixed controls to provide examples of the same expression across identities.
4. Extract the 768-dimensional CLS token from each render with frozen DINOv3 ViT-B/16 at 384 × 384. Subtract the neutral feature from the expressive feature. Estimate per-channel means and standard deviations on the training split and reuse those statistics at inference.

The shared condition is the pair *(action, strength)*. A source variant identifies a particular realization. Each rig keeps its native coefficient values.

## Learn the shared representation

The [ExpressionProjector](../src/retargetingface/models.py) standardizes each feature difference, applies a 768 → 512 → 128 MLP with GELU and normalizes the resulting code to unit length.

- **Expression supervision** combines within-rig triplets with a strength ordering objective. Identical FLAME controls rendered on different shapes provide strict positives.
- **Conditional rig confusion** trains a discriminator to identify the rig given the expression code, action and strength. During projector updates, freeze the discriminator and move its posterior toward equal probability for the two rigs.
- **Cross-rig alignment** treats examples from the other rig with the same action and strength as positives. Multiple variants and shapes can match the same anchor. Exclude same-rig examples with the anchor’s condition from the candidate pool.

The first fit combines expression supervision and rig confusion. The second fit starts from a fresh initialization, reuses the first fit’s optimization schedule and adds cross-rig alignment. Freeze the selected projector before fitting any target predictor.

| Setting | Value |
| --- | --- |
| Per fit | 78 epochs × 465 projector updates |
| Discriminator updates per projector update | 5 |
| Optimizer | AdamW, betas (0.9, 0.95), epsilon 1e-10, gradient norm limit 1 |
| Projector learning rate and weight decay | 2e-4 and 1e-2 |
| Discriminator learning rate and weight decay | 3e-4 and 1e-4 |
| Learning rate schedule | Cosine decay to 10% of the initial rate |
| Confusion weight | Zero for 2,000 steps, then linear growth to 0.2 over 4,000 steps |
| Alignment weight and temperature | 0.25 and 0.1 in the second fit |

## Train one predictor per target

For each target rig, encode its own expressive and neutral renders. Use the controls that produced the expressive render as the label. This lets each predictor learn from examples on its own rig. At inference, the same predictor accepts a code from another source.

Each predictor has a normalized input projection and three residual blocks with a twofold expansion. The FLAME and ARKit predictors use a hidden width of 512 and dropout of 0.05. Both use AdamW, a learning rate of 3e-4 with cosine decay to 3e-5, weight decay of 1e-4 and a batch size of 256.

| Rig | Supervision | Training or selection |
| --- | --- | --- |
| FLAME | Standardized squared error over expression, jaw and eyelid blocks with weights 0.6, 0.2 and 0.2 | 17,000 updates, 192 natural and 64 canonical-zero examples per batch |
| ARKit | Standardized coefficient error plus an auxiliary activation loss with weight 0.1 and threshold 0.01 | 12,750 updates, 256 natural examples per batch |
| GNM | Normalized squared error over active controls | Validation selected update 33,500 |
| MHR | Normalized squared error over active controls | Validation selected update 48,500 |

For FLAME and ARKit, select the checkpoint with the lowest average coefficient reconstruction error over the four nonneutral validation views. At inference, FLAME uses a sigmoid for its two eyelid channels and ARKit uses only its coefficient head.

### Attach another rig

Keep the visual backbone, normalization, projector and existing predictors frozen. Prepare codes from the new rig’s own paired renders and fit a predictor to its native controls. Estimate control statistics on nonneutral training examples and mask channels with standard deviation below 1e-5. Select the checkpoint by validation reconstruction error.

- **GNM** uses a 512-wide trunk initialized from the FLAME predictor, with dropout 0.2 and a separate branch for the final 33 channels. All predictor parameters are then fitted to GNM controls.
- **MHR** uses a newly initialized 1,024-wide trunk with dropout 0.1 and standardizes the input codes with MHR training statistics.

Both use batches of 256 and evaluate every 500 updates. GNM starts at a learning rate of 1e-4 with weight decay 0.01. MHR starts at 3e-4 with weight decay 0.001. The [output schema](controls.json) gives each rig’s control layout.
