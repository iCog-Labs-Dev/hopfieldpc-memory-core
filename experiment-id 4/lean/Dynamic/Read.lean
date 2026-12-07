import Mathlib.Analysis.Normed.Module.Basic
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

/-! One softmax read over the active slots of `masked_centered_retrieve`. -/
namespace Exp4.Dynamic

variable {ι E : Type*} [Fintype ι]
variable [NormedAddCommGroup E] [NormedSpace ℝ E]

noncomputable def weight (logit : ι → ℝ) (i : ι) : ℝ :=
  Real.exp (logit i) / ∑ j, Real.exp (logit j)

noncomputable def readout (logit : ι → ℝ) (value : ι → E) : E :=
  ∑ i, weight logit i • value i

private theorem denominator_pos (s : ι → ℝ) (t : ι) : 0 < ∑ j, Real.exp (s j) :=
  Finset.sum_pos' (fun j _ => (Real.exp_pos (s j)).le) ⟨t, Finset.mem_univ _, Real.exp_pos _⟩

theorem weight_pos (s : ι → ℝ) (i : ι) : 0 < weight s i :=
  div_pos (Real.exp_pos _) (denominator_pos s i)

theorem weights_sum_one (s : ι → ℝ) (t : ι) : ∑ i, weight s i = 1 := by
  simp only [weight, div_eq_mul_inv, ← Finset.sum_mul]
  exact mul_inv_cancel₀ (denominator_pos s t).ne'

variable [DecidableEq ι]

/-- A logit gap bounds the mass allotted to all competing active slots. -/
theorem competitor_mass_bound (s : ι → ℝ) (t : ι) (gap : ℝ)
    (separation : ∀ i, i ≠ t → s i ≤ s t - gap) :
    let others := Finset.univ.erase t
    let c := (others.card : ℝ) * Real.exp (-gap)
    ∑ i ∈ others, weight s i ≤ c / (1 + c) := by
  intro others c
  have pointwise (i : ι) (hi : i ∈ others) :
      weight s i ≤ Real.exp (-gap) * weight s t := by
    have h := Real.exp_le_exp.mpr (separation i (Finset.mem_erase.mp hi).1)
    rw [sub_eq_add_neg, Real.exp_add, mul_comm] at h
    unfold weight
    rw [← mul_div_assoc]
    exact div_le_div_of_nonneg_right h (denominator_pos s t).le
  have bound : ∑ i ∈ others, weight s i ≤ c * weight s t := by
    calc
      _ ≤ ∑ _i ∈ others, Real.exp (-gap) * weight s t := Finset.sum_le_sum pointwise
      _ = c * weight s t := by simp [c, nsmul_eq_mul, mul_assoc]
  have total : (∑ i ∈ others, weight s i) + weight s t = 1 :=
    (Finset.sum_erase_add _ _ (Finset.mem_univ t)).trans (weights_sum_one s t)
  have hc : 0 ≤ c := mul_nonneg (Nat.cast_nonneg _) (Real.exp_pos _).le
  apply (le_div_iff₀ (by linarith : 0 < 1 + c)).2
  nlinarith [congrArg (fun x : ℝ => c * x) total]

/-- Read error in any real normed vector space, e.g. just the retrieved bottom pixels.
The target need not coincide with the winning prototype. -/
theorem recall_error_bound (s : ι → ℝ) (value : ι → E) (t : ι) (target : E)
    (gap radius : ℝ) (hr : 0 ≤ radius)
    (separation : ∀ i, i ≠ t → s i ≤ s t - gap)
    (spread : ∀ i, i ≠ t → ‖value i - value t‖ ≤ radius) :
    let c := ((Finset.univ.erase t).card : ℝ) * Real.exp (-gap)
    ‖readout s value - target‖ ≤ c / (1 + c) * radius + ‖value t - target‖ := by
  intro c
  let others := Finset.univ.erase t
  have centered : readout s value - value t = ∑ i ∈ others, weight s i • (value i - value t) := by
    have extend := Finset.sum_erase_add Finset.univ
      (fun i => weight s i • (value i - value t)) (Finset.mem_univ t)
    simp only [sub_self, smul_zero, add_zero] at extend
    rw [show others = Finset.univ.erase t from rfl, extend]
    simp only [smul_sub, Finset.sum_sub_distrib, ← Finset.sum_smul, weights_sum_one s t, one_smul, readout]
  have err : ‖readout s value - value t‖ ≤ c / (1 + c) * radius := by
    rw [centered]
    calc
      _ ≤ ∑ i ∈ others, ‖weight s i • (value i - value t)‖ := norm_sum_le _ _
      _ ≤ ∑ i ∈ others, weight s i * radius := by
        apply Finset.sum_le_sum
        intro i hi
        rw [norm_smul, Real.norm_eq_abs, abs_of_pos (weight_pos s i)]
        exact mul_le_mul_of_nonneg_left (spread i (Finset.mem_erase.mp hi).1) (weight_pos s i).le
      _ = (∑ i ∈ others, weight s i) * radius := (Finset.sum_mul ..).symm
      _ ≤ _ := mul_le_mul_of_nonneg_right (competitor_mass_bound s t gap separation) hr
  calc
    _ ≤ ‖readout s value - value t‖ + ‖value t - target‖ := by
      simpa only [dist_eq_norm] using dist_triangle (readout s value) (value t) target
    _ ≤ _ := add_le_add_right err _

omit [NormedSpace ℝ E] in
/-- Strict separation by twice the error radius guarantees unique nearest-target recall. -/
theorem correct_nearest {out target rival : E} {bound : ℝ}
    (err : ‖out - target‖ ≤ bound) (apart : 2 * bound < ‖target - rival‖) :
    ‖out - target‖ < ‖out - rival‖ := by
  have triangle := dist_triangle target out rival
  rw [dist_comm target out] at triangle
  simp only [dist_eq_norm] at triangle
  linarith

/-- The actual softmax read is closer to the intended target than to any rival
satisfying the separation certificate, including after intervening writes. -/
theorem recall_certificate (s : ι → ℝ) (value : ι → E) (t : ι) (target rival : E)
    (gap radius : ℝ) (hr : 0 ≤ radius)
    (separation : ∀ i, i ≠ t → s i ≤ s t - gap)
    (spread : ∀ i, i ≠ t → ‖value i - value t‖ ≤ radius)
    (apart : let c := ((Finset.univ.erase t).card : ℝ) * Real.exp (-gap)
             2 * (c / (1 + c) * radius + ‖value t - target‖) < ‖target - rival‖) :
    ‖readout s value - target‖ < ‖readout s value - rival‖ :=
  correct_nearest (recall_error_bound s value t target gap radius hr separation spread) apart

/-- Sufficient retention condition across any sequence of writes with the same
active slot identities. Logit drift costs at most twice its bound in the gap;
value drift increases diameter by at most twice its bound. -/
theorem retention_after_drift (before after : ι → ℝ) (old new : ι → E)
    (t : ι) (target rival : E) (gap radius h d : ℝ) (hr : 0 ≤ radius) (hd : 0 ≤ d)
    (sep : ∀ i, i ≠ t → before i ≤ before t - gap)
    (spread : ∀ i, i ≠ t → ‖old i - old t‖ ≤ radius)
    (logitDrift : ∀ i, |after i - before i| ≤ h)
    (valueDrift : ∀ i, dist (new i) (old i) ≤ d)
    (apart : let c := ((Finset.univ.erase t).card : ℝ) * Real.exp (-(gap - 2*h))
             2 * (c / (1+c) * (radius + 2*d) + ‖old t - target‖ + d) < ‖target - rival‖) :
    ‖readout after new - target‖ < ‖readout after new - rival‖ := by
  have sep' (i : ι) (hi : i ≠ t) : after i ≤ after t - (gap - 2*h) := by
    linarith [(abs_le.mp (logitDrift i)).2, (abs_le.mp (logitDrift t)).1, sep i hi]
  have spread' (i : ι) (hi : i ≠ t) : ‖new i - new t‖ ≤ radius + 2*d := by
    rw [← dist_eq_norm]
    have mid : dist (old i) (old t) ≤ radius := by simpa only [dist_eq_norm] using spread i hi
    have ht : dist (old t) (new t) ≤ d := by rw [dist_comm]; exact valueDrift t
    linarith [dist_triangle (new i) (old i) (new t), dist_triangle (old i) (old t) (new t), valueDrift i]
  have ht : ‖new t - target‖ ≤ ‖old t - target‖ + d := by
    simp only [← dist_eq_norm]
    linarith [dist_triangle (new t) (old t) target, valueDrift t]
  apply recall_certificate after new t target rival (gap - 2*h) (radius + 2*d) (by linarith) sep' spread'
  dsimp at apart ⊢
  linarith

end Exp4.Dynamic
