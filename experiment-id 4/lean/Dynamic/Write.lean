import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! One coordinate of `responsibility_kalman_momentum_step`, before the optional
similarity penalty. The slot-wide gain and momentum coefficients are shared by all
coordinates. The input r is the responsibility after clamping to [0,1]. -/
namespace Exp4.Dynamic

noncomputable def gain (p noise r john eps gainEps : ℝ) : ℝ :=
  p / (p + noise / (r + eps) ^ john + gainEps)

noncomputable def nextVelocity (x y v keep : ℝ) : ℝ := keep * v + (1 - keep) * (y - x)

noncomputable def writeCoord (x y v k keep : ℝ) : ℝ := x + k * nextVelocity x y v keep

theorem gain_bounds {p noise r john eps gainEps : ℝ}
    (hp : 0 < p) (hn : 0 < noise) (hr : 0 ≤ r) (he : 0 < eps) (hg : 0 ≤ gainEps) :
    0 < gain p noise r john eps gainEps ∧ gain p noise r john eps gainEps < 1 := by
  have effective : 0 < noise / (r + eps) ^ john :=
    div_pos hn (Real.rpow_pos_of_pos (by linarith) _)
  have denom : 0 < p + noise / (r + eps) ^ john + gainEps := by linarith
  exact ⟨div_pos hp denom, (div_lt_one denom).2 (by linarith)⟩

/-- For fixed uncertainty and noise, increasing responsibility increases the gain. -/
theorem gain_strictMono {p noise john eps gainEps : ℝ} (hp : 0 < p) (hn : 0 < noise)
    (hj : 0 < john) (he : 0 < eps) (hg : 0 ≤ gainEps)
    {r₁ r₂ : ℝ} (hr : 0 ≤ r₁) (hlt : r₁ < r₂) :
    gain p noise r₁ john eps gainEps < gain p noise r₂ john eps gainEps := by
  have ha : 0 < r₁ + eps := by linarith
  have hpow := Real.rpow_lt_rpow ha.le (add_lt_add_right hlt eps) hj
  have hnoise := div_lt_div_of_pos_left hn (Real.rpow_pos_of_pos ha john) hpow
  have hb : 0 < (r₂ + eps) ^ john := Real.rpow_pos_of_pos (by linarith) _
  have hden : 0 < p + noise / (r₂ + eps) ^ john + gainEps := by linarith [div_pos hn hb]
  exact div_lt_div_of_pos_left hp hden (by linarith)

theorem retention_bounds {momentum r : ℝ} (hm : 0 ≤ momentum) (hm' : momentum ≤ 1)
    (hr : 0 ≤ r) : 0 ≤ momentum ^ r ∧ momentum ^ r ≤ 1 :=
  ⟨Real.rpow_nonneg hm _, Real.rpow_le_one hm hm' hr⟩

/-- A general step has an incoming-data term and a carried-velocity term. -/
theorem write_displacement (x y v : ℝ) {k keep : ℝ}
    (hk : 0 ≤ k) (hc : 0 ≤ keep) (hc' : keep ≤ 1) :
    |writeCoord x y v k keep - x| ≤ k * (keep * |v| + (1 - keep) * |y - x|) := by
  have h := abs_add_le (keep * v) ((1 - keep) * (y - x))
  simp only [abs_mul, abs_of_nonneg hc, abs_of_nonneg (sub_nonneg.mpr hc')] at h
  simpa [writeCoord, nextVelocity, abs_mul, abs_of_nonneg hk] using
    mul_le_mul_of_nonneg_left h hk

/-- With zero incoming velocity the residual contracts by an explicit factor. -/
theorem write_from_rest (x y : ℝ) {k keep : ℝ}
    (hk : 0 ≤ k) (hk' : k < 1) (hc : 0 ≤ keep) (hc' : keep ≤ 1) :
    |writeCoord x y 0 k keep - y| = (1 - k * (1 - keep)) * |x - y| ∧
    |writeCoord x y 0 k keep - y| ≤ |x - y| := by
  have hcoeff : k * (1 - keep) ≤ 1 :=
    (mul_le_mul_of_nonneg_left (by linarith : 1 - keep ≤ 1) hk).trans (by simpa using hk'.le)
  have h : 0 ≤ k * (1 - keep) := mul_nonneg hk (sub_nonneg.mpr hc')
  have identity : writeCoord x y 0 k keep - y = (1 - k * (1 - keep)) * (x - y) := by
    unfold writeCoord nextVelocity
    ring
  rw [identity, abs_mul, abs_of_nonneg (sub_nonneg.mpr hcoeff)]
  exact ⟨rfl, by nlinarith [mul_nonneg h (abs_nonneg (x - y))]⟩

/-- Uncertainty clipping in the tensor update, including at either endpoint. -/
theorem uncertainty_bounds (p k r john q lo hi : ℝ) (h : lo ≤ hi) :
    let posterior := min hi (max lo ((1 - k) * p + r ^ john * q))
    lo ≤ posterior ∧ posterior ≤ hi :=
  ⟨le_min h (le_max_left ..), min_le_left ..⟩

/-- A Lyapunov function for one coordinate and a fixed target. Its metric
depends on the gain and velocity retention used for that step. -/
noncomputable def energy (x y v k keep : ℝ) : ℝ :=
  (x - y)^2 + (k / (1 - keep) - k^2) * v^2

theorem energy_drop (x y v k keep : ℝ) (ha : keep < 1) :
    energy x y v k keep -
      energy (writeCoord x y v k keep) y (nextVelocity x y v keep) k keep =
      k * (1 - keep) * (x - y)^2 + k * (1 + keep - k) * v^2 := by
  unfold energy writeCoord nextVelocity
  field_simp [ne_of_gt (sub_pos.mpr ha)]
  ring

/-- Every trajectory of repeated writes to the same target with fixed
coefficients has a geometric energy bound, including nonzero incoming velocity. -/
theorem fixed_target_geometric (x v : ℕ → ℝ) (y k keep : ℝ)
    (hk : 0 < k) (hk' : k < 1) (ha : 0 ≤ keep) (ha' : keep < 1)
    (hx : ∀ n, x (n+1) = writeCoord (x n) y (v n) k keep)
    (hv : ∀ n, v (n+1) = nextVelocity (x n) y (v n) keep) :
    ∃ rate : ℝ, 0 ≤ rate ∧ rate < 1 ∧
      ∀ n, energy (x n) y (v n) k keep ≤ rate^n * energy (x 0) y (v 0) k keep := by
  let coeff := k / (1 - keep) - k^2
  have hb : 0 < 1 - keep := sub_pos.mpr ha'
  have hc : 0 < coeff := by
    apply sub_pos.mpr
    apply (lt_div_iff₀ hb).2
    nlinarith [mul_nonneg (sq_nonneg k) ha, mul_pos hk (sub_pos.mpr hk')]
  let loss := min (k * (1-keep)) (k * (1+keep-k) / coeff)
  have hpos : 0 < loss := lt_min (mul_pos hk hb) (div_pos (mul_pos hk (by linarith)) hc)
  have h₁ : loss ≤ k * (1-keep) := min_le_left ..
  have h₂ : loss * coeff ≤ k * (1+keep-k) := (le_div_iff₀ hc).1 (min_le_right ..)
  have hrate : 0 ≤ 1-loss := by nlinarith [mul_nonneg hk.le ha]
  refine ⟨1-loss, hrate, by linarith, ?_⟩
  intro n
  induction n with
  | zero => simp
  | succ n ih =>
    have diss := energy_drop (x n) y (v n) k keep ha'
    rw [← hx n, ← hv n] at diss
    have dec : energy (x (n+1)) y (v (n+1)) k keep ≤ (1-loss) * energy (x n) y (v n) k keep := by
      have changeBound : loss * energy (x n) y (v n) k keep ≤
          k * (1-keep) * (x n-y)^2 + k * (1+keep-k) * (v n)^2 := by
        change loss * ((x n-y)^2 + coeff * (v n)^2) ≤ _
        rw [mul_add, ← mul_assoc]
        exact add_le_add (mul_le_mul_of_nonneg_right h₁ (sq_nonneg _))
          (mul_le_mul_of_nonneg_right h₂ (sq_nonneg _))
      linarith
    calc
      _ ≤ _ := dec
      _ ≤ (1-loss) * ((1-loss)^n * energy (x 0) y (v 0) k keep) :=
        mul_le_mul_of_nonneg_left ih hrate
      _ = _ := by rw [pow_succ]; ring

/-- The momentum term permits a prototype to get farther from the current
observation, even with positive noises, r = 1, and momentum 0.9. -/
theorem momentum_overshoot :
    |writeCoord 0 1 10 (gain 1 1 1 1 (1 / 100000000) (1 / 100000000))
      ((0.9 : ℝ) ^ (1 : ℝ)) - 1| > |(0 : ℝ) - 1| := by
  norm_num [writeCoord, nextVelocity, gain, Real.rpow_one, abs_of_nonneg, abs_of_nonpos]

end Exp4.Dynamic
