<h1 align="center">RetargetingFace</h1>

<p align="center">
  <strong>Bridging Heterogeneous Facial-Control Spaces<br>with a Shared Expression Representation</strong>
</p>

<p align="center">
  <a href="https://github.com/ShawnL1N/RetargetingFace/releases"><img src="https://img.shields.io/badge/Models-Safetensors-235AC6?style=flat-square" alt="Model weights" height="23"></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/Python-3.10%2B-0B766E?style=flat-square" alt="Python 3.10+" height="23"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/Code-MIT-566578?style=flat-square" alt="MIT license" height="23"></a>
</p>

<p align="center">
  <a href="#demo">Demo</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="#image-pairs">Image pairs</a> &nbsp;·&nbsp;
  <a href="#target-controls">Target controls</a> &nbsp;·&nbsp;
  <a href="docs/TRAINING.md">Training</a>
</p>

---

## Overview

RetargetingFace transfers facial expressions between rigs while keeping the result editable in the target rig’s native controls. A shared encoder captures what changes between a neutral face and an expressive one. Each target predictor trains once on its own rig’s controls. To switch targets, reuse the expression code and select a different predictor.

<p align="center">
  <img src="media/method.png" alt="An expressive render and a neutral render pass through a shared backbone. A projector encodes the feature difference and the selected predictor produces target controls." width="100%">
</p>

## Demo

**FLAME → ARKit.** The two rows show an open-mouth smile and raised brows with an open mouth. The first column shows the source. The second shows RetargetingFace.

![FLAME to ARKit comparisons for an open-mouth smile and raised brows](media/flame-to-arkit.png)

**ARKit → FLAME.** The source moves its mouth to one side in the first row, then closes one eye while opening its mouth in the second.

![ARKit to FLAME comparisons for lateral mouth movement and unilateral eye closure](media/arkit-to-flame.png)

**Adding new rigs.** GNM and MHR each use one additional target predictor. Each pair below shows the source on the left and the retargeted expression on the right.

![Six transfers among FLAME, GNM and MHR](media/new-rigs.png)

## Quick start

Run the example on a CPU with Python 3.10 or newer. The included feature vector comes from the expressive and neutral renders in the overview.

```bash
git clone https://github.com/ShawnL1N/RetargetingFace.git
cd RetargetingFace
python -m pip install -e .
retargetingface download --targets arkit
retargetingface predict --residual examples/residual.npy --target arkit --output outputs/arkit.npy
```

The result is one row of 51 ARKit blendshape weights. In this example the left and right smile weights are approximately **0.735** and **0.630**, and the jaw opening is **0.402**. You can read them by name using the [channel map](docs/controls.json).

```python
import json
from pathlib import Path

import numpy as np

names = json.loads(Path("docs/controls.json").read_text())["arkit"]["ordered_names"]
controls = dict(zip(names, np.load("outputs/arkit.npy")[0]))
for name in ("mouthSmileLeft", "mouthSmileRight", "jawOpen"):
    print(name, round(float(controls[name]), 3))
```

### Drive several rigs with one expression

Run `retargetingface download` to install the shared projector and all four predictors. To save space, list only the targets you need after `--targets`. The downloader checks every file against the [SHA-256 manifest](src/retargetingface/weights.json) and reuses verified files in `weights/`.

If the release requires access, sign in with the GitHub CLI and run `gh release download v1.0.0 --repo ShawnL1N/RetargetingFace --pattern "*.safetensors" --dir weights --skip-existing`. The loader verifies the same checksums at inference.

```python
import numpy as np
from retargetingface import RetargetingFace

model = RetargetingFace("weights", device="cpu")
code = model.encode_residual(np.load("examples/residual.npy"))
for target in ("flame", "arkit", "gnm", "mhr"):
    controls = model.predict(code, target)
    print(target, tuple(controls.shape))
```

## Image pairs

Use two renders of the same character. Keep the pose, camera, lighting and crop fixed, and change only the expression. The example below uses the two inputs from the overview.

<p align="center">
  <img src="examples/expression.png" alt="Source expression" width="160">
  &nbsp;&nbsp;&nbsp;
  <img src="examples/neutral.png" alt="Matched neutral" width="160">
</p>

Install the image dependencies and obtain [DINOv3 ViT-B/16](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m) under its provider’s terms. Point `--backbone` to the local Hugging Face model directory containing the configuration, image processor and model weights.

```bash
python -m pip install -e ".[images]"
retargetingface predict --expression examples/expression.png --neutral examples/neutral.png --backbone pretrained/dinov3-vitb16 --target arkit --output outputs/from_images.npy
```

The encoder processes both renders at 384 × 384 and subtracts the neutral CLS token from the expressive one. To reuse these features, pass the resulting `[N, 768]` float32 array to `model.encode_residual`. Add `--device cuda:0` to either prediction command to use a GPU.

## Target controls

Each output is a float32 NumPy array with one row per expression. Use the [control layout](docs/controls.json) to apply it to your target rig in your own renderer.

| Target | Width | Output convention |
| --- | ---: | --- |
| `flame` | 55 | SMIRK order with 50 expression, 3 jaw axis-angle and 2 eyelid values |
| `arkit` | 51 | Named blendshape weights in [0, 1] |
| `gnm` | 383 | Coefficients in GNM expression basis order |
| `mhr` | 72 | MHR facial controls in [0, 2] |

## Training

The [training guide](docs/TRAINING.md) describes how to construct matched examples, learn a shared expression code and train each predictor on its own rig. The inference code uses pretrained weights from [GitHub Releases](https://github.com/ShawnL1N/RetargetingFace/releases).

## Tests

Download all four predictors and compare the controls for the example pair against saved outputs from the reference implementation.

```bash
retargetingface download
python -m unittest discover -s tests -v
```

## License

The project code is available under the [MIT License](LICENSE). DINOv3, rig models, meshes and rendering assets are available separately under their respective terms.
