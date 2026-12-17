This patch keeps the training / testing scripts unchanged and only updates the model-side innovation modules.

What changed:
1. `model/view_gating.py`
   - Replaced softmax-style feature shrinking with confidence-adaptive residual scaling around 1.0.
   - This is safer for S0 and still allows stronger transfer-oriented adaptation on colder S1/S2 pairs.

2. `model/warm_pair_expert.py`
   - Added a zero-init residual pair expert.
   - It is stronger on warm / semi-warm pairs and mainly targets S0 macro-F1 / recall / precision.

3. `model/mskt_utils.py`
   - Added transfer confidence estimation and arbitrary pair similarity computation.
   - This lets the model know when a Top-K transfer is reliable.

4. `model/grid_cross5_model_S0_86.py`
   `model/grid_cross5_model_S1_86.py`
   `model/grid_cross5_model_S2_86.py`
   - Use both MSKT Top-K transfer and the provided similar-drug bridge (`simdrug1s`, `simdrug2s`) in a confidence-weighted way.
   - Use the new residual view fusion and warm pair expert.

What did NOT change:
- training scripts
- test scripts
- LTF loss implementation
- epoch selection logic
- `model.eval()` behavior inside epoch testing

So this patch is suitable for ablation against the current `codes.zip` because the training pipeline is intentionally left unchanged.
