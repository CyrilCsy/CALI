# Capacity-Aware Latent Interface (CALI)

> **Last Edited By:** Codex (GPT-6)

Research materials for *Small Generative Models Learn Better in Latent Coordinates Shaped by Large Ones* by Shiyu Chen and Jinjia Zhou, Hosei University.

CALI learns an invertible change of coordinates for a frozen visual tokenizer. A wide generative model shapes the interface. A new model then trains in the frozen coordinates and applies the inverse before decoding.

## Reuse an interface

Choose the file that matches the tokenizer, normalization and prediction target. In the main DiT-S comparison, use `S_B` for velocity prediction and `S_Bx` for clean-latent prediction. The corresponding self-shaped controls are `S_S` and `S_Sx`.

| File in [interfaces/](interfaces/) | Tokenizer | Shaper | Prediction |
| --- | --- | --- | --- |
| S_B.npz | RAE-DINOv2 | DiT-B | Velocity |
| S_S.npz | RAE-DINOv2 | DiT-S | Velocity |
| S_L.npz | RAE-DINOv2 | DiT-L | Velocity |
| S_Bx.npz | RAE-DINOv2 | DiT-B | Clean latent |
| S_Sx.npz | RAE-DINOv2 | DiT-S | Clean latent |
| S_B_MAE.npz | RAE-MAE | DiT-B | Velocity |

Use Python 3 and NumPy. Run the example from the repository root. Replace the zero input with normalized tokens in row-vector format. During generation, use the inverse on samples from the model trained in the same coordinates.

```python
import numpy as np

with np.load("interfaces/S_B.npz", allow_pickle=False) as params:
    W, b, Winv = (params[key] for key in ("W", "b", "Winv"))

z = np.zeros((1, 256, 768), dtype=np.float32)
a = np.dot(z, W) + b
z_back = np.dot(a - b, Winv)
np.testing.assert_allclose(z_back, z, atol=1e-6)
```

The files store the original float32 tensors. The offset already incorporates the training-token mean. See the [manifest](interfaces/manifest.csv) for freezing steps and file hashes.

## Check the results

- [Table 1](results/table_1.csv) gives the main comparisons. Use the self-shaped and CALI rows for each DiT-S prediction target to compare shapers at equal target compute. Dedicated shaping adds a separate cost, as described in Appendix C.
- [Figure 4](results/figure_4.csv) contains the learning curves. [Table 3](results/table_3.csv) and [Figure 5](results/figure_5a.csv) cover the mechanism diagnostics. The [data dictionary](results/README.txt) describes all 12 CSV files, including unmeasured conditions and the EMA conventions.
- Run `python3 verify.py` to check file integrity, matrix dimensions and inverses, and the mapping from results to interface files. This check uses NumPy and runs on CPU.

## Reference code and external assets

[code/cali.py](code/cali.py) provides PyTorch implementations of the trainable stretch, reference loss and frozen interface. See [usage](code/USAGE.txt) for training and inference examples. Use a compatible installation of PyTorch 2.x and NumPy. The code focuses on the interface. The full training and evaluation pipeline, model checkpoints and image data are outside this archive.

Obtain [ImageNet](https://www.image-net.org/download) and the [RAE assets](https://github.com/bytetriper/RAE) from their providers under their respective terms.
