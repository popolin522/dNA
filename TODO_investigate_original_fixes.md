# Todo: Investigate Original Bug Fixes for Regression

Status: COMPLETE — Findings below

---

## Audit Results: Original 8 Fixes (Round 1)

### Fix 1 — Continuous dims update with Gumbel-softmax ✅ VERIFIED CORRECT

**Commit:** `23889e5`
**What was fixed:** Continuous dimensions were never updated (manual gradient subtraction only touched logits)
**Verification:**
- `optimizer.step()` now receives full `(batch, 25)` design_params and full `(batch, 25)` gradients
- Both Gumbel logits (24 dims) and continuous (1 dim) are updated by the optimizer
- Clamping correctly slices `design_params[:, n_logits:]` (1 column) and `torch.cat` reconstructs `(batch, 25)`
- Dimension flow: (batch, 13) initial → concat [24 logits, 1 cont] → (batch, 25) → apply_gumbel → (batch, 13) → model ✅

**Verdict:** Fix is correct. No regression introduced.

---

### Fix 2 — best_designs constrained ⚠️ PARTIALLY BROKEN (new bug introduced)

**Commit:** `23889e5`
**What was fixed:** best_designs was unclamped (sourced from design_params_copy)
**What happened:** The fix changed the source to `design_params` but the comment is **factually wrong** and the bug persists on iteration 0.

**Root cause of new bug:** The loop order is:
1. `best_designs = design_params` (line 283) — **pre-step, pre-clamp**
2. `optimizer.step()` + clamping (lines 346–353)

On **iteration 0**: step has not been called yet when best_designs is recorded.

**Evidence:**
```python
# Line 277-283: best_designs updated BEFORE optimizer.step()
improved_mask = loss_per_sample < best_losses
best_losses[improved_mask] = loss_per_sample[improved_mask]
best_designs[improved_mask] = design_params[improved_mask].detach().clone()  # PRE-step!

# Line 346-353: optimizer.step() + clamping happens AFTER
design_params = self.optimizer.step(design_params, gradients.detach())
# clamping applied to design_params AFTER best_designs is already set
```

**Practical impact:** Minimal — initial designs from X_train are already within [0.1, 1.0] bounds. Bug only affects iteration 0 for samples that first improve on the initial evaluation. After iteration 0, best_designs is correctly sourced from post-step/post-clamp design_params.

**Fix needed:** Move best_designs update to AFTER the optimizer step, or clamp when recording.

**Verdict:** Fix introduced a new bug (wrong comment) and didn't fully fix the issue (iteration 0 remains unclamped).

---

### Fix 3 — optimizer.step() called instead of manual subtraction ✅ VERIFIED CORRECT

**Commit:** `23889e5`
**What was fixed:** Manual `design_params - lr * gradients` bypassed optimizer
**Verification:**
- `optimizer.step(design_params, gradients.detach())` is called for both Gumbel and non-Gumbel paths
- All optimizers (Adam, Momentum, RMSprop, LBFGS, Adagrad, GD) receive batched `(batch, dims)` tensors and compute element-wise updates — shape preserved correctly
- MomentumOptimizer.velocity initialized to zeros_like on first step (line 35-36)

**Verdict:** Fix is correct. No regression.

---

### Fix 4 — LBFGSOptimizer two-loop recursion ✅ VERIFIED CORRECT

**Commit:** `b209766`
**What was fixed:** LBFGSOptimizer.step() was a no-op
**Verification:**
- First step: falls back to gradient descent (correct, no history available)
- Two-loop recursion: mathematically correct L-BFGS direction computation
- Curvature condition: only records `(s, y)` pairs when `s^T y > 0`
- History size limiting: correctly pops oldest when `len > history_size`
- `prev_params` and `prev_grad` correctly track previous step's values for curvature computation

**Verdict:** Fix is correct. No regression.

---

### Fix 5 — device parameter respected ✅ VERIFIED CORRECT

**Commit:** `021cbde`
**What was fixed:** `device="cuda"` was always overwritten by CUDA availability
**Verification:**
```python
# New code (correct):
if device == "cuda" and not torch.cuda.is_available():
    device = "cpu"
device = torch.device(device)
```
- `device="cpu"`: always uses CPU (respects explicit choice) ✅
- `device="cuda"` + CUDA available: uses CUDA ✅
- `device="cuda"` + CUDA unavailable: falls back to CPU ✅

**Verdict:** Fix is correct. No regression.

---

### Fix 6 — Random seed aligned to 10 ⚠️ COMPATIBILITY CONCERN

**Commit:** `b740d0e`
**What was fixed:** train.py used rd_seed=42, sweep used 10 — now both use 10
**Verification:** Both files now use seed 10 ✅

**Compatibility concern:** Existing model checkpoints trained with seed=42 and their `scaler_y.pkl` (fit on seed=42 split) are incompatible with new code (seed=10). If a user loads old checkpoints with new code, the scaler was fit on a different train/val split.

**Recommendation:** If maintaining backward compatibility is needed, keep seed=42 in train.py. The sweep already uses 10 and is the more comprehensive run.

**Verdict:** Not a regression, but a compatibility break with existing checkpoints.

---

### Fix 7 — DESCRIPTOR_DIMS validation ✅ VERIFIED CORRECT

**Commit:** `098fa76`
**What was fixed:** BO descriptor regions hardcoded without validation
**Verification:**
- `DESCRIPTOR_DIMS = {"RDF": 18, "VC": 35, "BO": 140}` matches actual data dimensions ✅
- `validate_descriptor_dimensions()` compares `y_test.shape[1]` (scaled column count) against expected sum
- Scaling (MinMaxScaler) does NOT change the number of columns — it normalizes values per feature
- All descriptors validated correctly: BO+VC=175 ✅, RDF=18 ✅, BO=140 ✅, RDF+BO+VC=193 ✅

**Verdict:** Fix is correct. No regression.

---

### Fix 8 — EarlyStopping min_delta comparison ✅ VERIFIED CORRECT

**Commit:** `98d0ce8`
**What was fixed:** `val_loss > best_loss - min_delta` (wrong) → `val_loss > best_loss + min_delta` (correct)
**Verification with test cases:**
- Improvement by 2×min_delta: counter resets ✅ (correct)
- Improvement within min_delta (0.5×): counter resets ✅ (correct — within tolerance)
- Worsening by 2×min_delta: counter increments ✅ (correct)

**Verdict:** Fix is correct. No regression.

---

## Round 2 Findings: Additional Issues

### Fix 9 — best_designs unclamped on iteration 0 ⚠️ NEW BUG (from Round 2)

**Root cause:** Part of the Fix 2 change. See Fix 2 analysis above.

**Fix needed:** Move the best_designs recording to after the optimizer step, or clamp `design_params` before recording:
```python
# Option A: clamp before recording
design_params_for_best = design_params.detach().clone()
if self.use_gumbel_softmax:
    n_logits = self.n_discrete_dims * self.n_categories_per_dim
    continuous_part = design_params_for_best[:, n_logits:].clamp_(...)
# OR Option B: record from design_params_copy but apply constraints
```

**Verdict:** Real bug, needs fixing.

---

### Fix 10 — load_split_scale_data save_dir dependency ⚠️ FRAGILE (from Round 2)

**Root cause:** `load_split_scale_data()` saves `scaler_y.pkl` but relies on callers to create `save_dir` first.

**Current state:** Both callers (`__main__` and `run_sweep()`) create `save_dir` before calling — correct order. Not an active bug.

**Fix recommended:** Add `Path(save_dir).mkdir(parents=True, exist_ok=True)` inside `load_split_scale_data()` for defensive robustness.

**Verdict:** Not a regression. Fragile coupling, not an active bug.

---

## Summary

| Fix | Status | Issue |
|-----|--------|-------|
| 1. Continuous dims update | ✅ Correct | None |
| 2. best_designs constrained | ⚠️ New bug | Iteration 0 unclamped; wrong comment |
| 3. optimizer.step() called | ✅ Correct | None |
| 4. LBFGS two-loop | ✅ Correct | None |
| 5. device parameter | ✅ Correct | None |
| 6. seed alignment | ⚠️ Compat concern | Old checkpoints incompatible |
| 7. DESCRIPTOR_DIMS | ✅ Correct | None |
| 8. EarlyStopping | ✅ Correct | None |
| 9. best_designs unclamped | ⚠️ Needs fix | Same as Fix 2 |
| 10. save_dir mkdir | ⚠️ Fragile | Not active bug |

**Total: 6 correct, 2 need fixing, 2 are concerns only.**
