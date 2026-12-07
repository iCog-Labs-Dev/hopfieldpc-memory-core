import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Structural arithmetic used once a merge or spectral split has been selected. -/
namespace Exp4.Dynamic

/-- The merge fallback is used when the smoothed masses sum to at most eps. -/
noncomputable def mergeWeight (a b eps : ℝ) : ℝ := if a + b ≤ eps then 1 / 2 else a / (a + b + eps)

/-- Exact weight deficit, including the fallback branch. The ordinary merge
shrinks the sum of weights slightly because Python adds eps to the denominator. -/
theorem merge_weight_deficit (a b : ℝ) {eps : ℝ} (he : 0 < eps) :
    1 - (mergeWeight a b eps + mergeWeight b a eps) =
      if a + b ≤ eps then 0 else eps / (a + b + eps) := by
  by_cases h : a + b ≤ eps
  · simp [mergeWeight, h, add_comm b a]
    ring
  · have den : a + b + eps ≠ 0 := by linarith
    simp only [mergeWeight, add_comm b a, if_neg h]
    field_simp

/-- Fission puts symmetric children around the weighted feature mean. This
holds per coordinate for any displacement chosen by the spectral routine. -/
theorem split_midpoint (mean delta : ℝ) :
    ((mean + delta) + (mean - delta)) / 2 = mean := by ring

noncomputable def childVariance (parent spread floor cap : ℝ) : ℝ :=
  min cap (max floor (parent - spread))

/-- Here spread is the squared displacement norm divided by the feature
dimension. The floor may force an excess over the parent uncertainty budget. -/
theorem split_variance_budget {parent spread floor cap : ℝ}
    (hp : parent ≤ cap) (hd : 0 ≤ spread) (hf : floor ≤ cap) :
    childVariance parent spread floor cap + spread = max parent (floor + spread) := by
  unfold childVariance
  rw [min_eq_right (max_le hf (by linarith))]
  by_cases h : floor ≤ parent - spread
  · rw [max_eq_right h, max_eq_left (by linarith)]
    ring
  · rw [max_eq_left (le_of_not_ge h), max_eq_right (by linarith)]

theorem split_conserves_iff {parent spread floor cap : ℝ}
    (hp : parent ≤ cap) (hd : 0 ≤ spread) (hf : floor ≤ cap) :
    childVariance parent spread floor cap + spread = parent ↔ floor + spread ≤ parent := by
  rw [split_variance_budget hp hd hf, max_eq_left_iff]

end Exp4.Dynamic
