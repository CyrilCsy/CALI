CALI | Numerical results
Small Generative Models Learn Better in Latent Coordinates Shaped by Large Ones

The CSV files contain the paper's table entries and the plotted data points.
The data come from class-conditional ImageNet-1K generation at 256 x 256 with
RAE-DINOv2, except where the tokenizer column specifies RAE-MAE. The filenames
follow the paper. Figure 1 is a schematic. Figures 3 and C.2 show sample images.

Conventions
-----------
* UTF-8, comma-separated fields, one header row. Empty fields mark quantities
  that do not apply or were not reported. The files retain the precision of
  the tables and plotting data. The suffix _pct denotes percentage units.
* The prediction column uses velocity or x (direct clean-latent prediction).
  The model column names the target. A shaper learns the interface. Continue
  keeps its weights after freezing. Restart trains a new target from scratch.
  The matrix column gives the matching NPZ filename without its extension.
* One compute-equivalent epoch costs as many training FLOPs as one epoch of
  the target model without an interface. The tables use 80 such epochs.
  DiT-B in Tables 1 and 2 includes shaping. DiT-S transfer and self-shaped
  comparisons hold target compute fixed and account for shaping separately.
  Appendix C gives the additional cost of shaping exclusively for transfer.
* FID-10K and FID-50K use 10 and 50 images per class, respectively. Lower FID
  and spatial FID (sFID) are better. Higher Inception Score, precision and
  recall are better. Inception Score uses ten splits after shuffling. EMA
  denotes an exponential moving average of weights. Raw uses checkpoint
  weights directly. Scores are unguided unless labeled guided or in Table C.2.

Tables
------
table_1.csv    EMA results. Only guided_fid_50k uses classifier-free guidance
               at cfg_scale. Table C.2 gives the scale selection and metrics.
table_2.csv    DiT-B, velocity. Interface sizes are effective parameter counts
               rounded as in the paper (K thousands, M millions). The objective
               comparison in rows 2 and 3 uses raw FID-10K because EMA fails
               in row 3. Row 5 includes shaping in the total budget.
table_3.csv    DiT-S, raw weights. Variance captured is relative to the best
               384-dimensional subspace in interface coordinates a. The width
               floor is a share of loss in a. Projection error uses the top
               384 principal directions in tokenizer coordinates z. Both MSEs
               are per dimension in z. Oracle decoding preserves true inside
               components and samples the rest. The reconstruction row gives
               the reference FID for this diagnostic.
table_c1.csv   EMA results keyed to Table 2 rows, followed by raw DiT-S results.
table_c2.csv   EMA with classifier-free guidance. Columns fid_10k_cfg_1_5
               through fid_10k_cfg_4 give FID at scales 1.5, 2, 3 and 4.
               The lowest FID-10K selects cfg_scale. The remaining metrics use
               50,000 fresh samples at that scale.

Figures
-------
figure_2.csv   DiT-B, velocity, full training cost. All curves use restarted
               EMA. The baseline endpoint is 22.90 here and 22.94 with EMA
               from initialization in Table 1. The arrow is interpolated.
figure_4.csv   DiT-S, target training cost only. Intermediate points use
               restarted EMA. The final points use EMA from initialization.
figure_5a.csv  Error per dimension without an interface at epoch 80, raw
               weights. The floor is analytical. The DiT-B curve appears
               only for velocity prediction.
figure_5b.csv  Mean directional gain at freezing. The nonlinear curve uses
               the stretch from an affine fit to the nonlinear interface.
figure_5c.csv  DiT-S total error in z at epoch 80, raw weights. Each value
               equals 100 * (adapted / baseline - 1) for the same band and
               prediction target. S_Sx has gains in Figure 5b but no error
               measurements by band or corresponding row in Table 3.
               All Figure 5 panels use 12 bands of 64 principal directions
               in z ordered from highest to lowest variance.
figure_6.csv   EMA FID-50K reduction, 100 * (1 - adapted / baseline), computed
               before rounding the scores. DiT-B uses Continue with its own
               interface and Restart with the DiT-L interface. The DiT-L
               shaper was tested only for velocity prediction.
figure_c1.csv  DiT-B, velocity, raw weights. The nonlinear interfaces train
               jointly throughout. Detach output and Detach error indicate
               where the gradient stops in the reference term.
