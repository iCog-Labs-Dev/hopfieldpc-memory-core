import Dynamic.Read
import Dynamic.Write
import Mathlib.Analysis.SpecificLimits.Basic

namespace Exp4.Dynamic

open Filter
open scoped Topology

/-- With one active slot, every query reads its entire value. -/
theorem singleton_read (logit : Fin 1 → ℝ) (value : ℝ) :
    readout logit (fun _ => value) = value := by
  simp only [readout, ← Finset.sum_smul, weights_sum_one logit 0, one_smul]

/-- The one-slot write with P=1, R=63/64, John exponent 1, both stabilizers
1/8 and zero momentum is exactly an average for every incoming velocity. -/
theorem half_gain_write (x y v : ℝ) :
    writeCoord x y v (gain 1 (63 / 64) 1 1 (1 / 8) (1 / 8)) ((0 : ℝ) ^ (1 : ℝ)) =
      (x + y) / 2 := by
  norm_num [gain, writeCoord, nextVelocity]
  ring

/-- Start just after writing the old cue with target 0. Subsequent targets
alternate between 1 (the new cue) and 0 (the old cue). -/
def alternatingTarget (n : ℕ) : ℝ := if n % 2 = 0 then 1 else 0

noncomputable def alternatingState : ℕ → ℝ
  | 0 => 0
  | n + 1 => (alternatingState n + alternatingTarget n) / 2

private theorem even_step (n : ℕ) :
    alternatingState (2*n+1) = (alternatingState (2*n) + 1) / 2 := by
  simp [alternatingState, alternatingTarget]

private theorem odd_step (n : ℕ) :
    alternatingState (2*(n+1)) = alternatingState (2*n+1) / 2 := by
  rw [show 2*(n+1) = (2*n+1)+1 by omega, alternatingState]
  simp [alternatingTarget, Nat.add_mod]

theorem alternating_even_state (n : ℕ) :
    alternatingState (2*n) = (1 - (1/4 : ℝ)^n) / 3 := by
  induction n with
  | zero => norm_num [alternatingState]
  | succ n ih =>
    rw [odd_step, even_step, ih, pow_succ]
    ring

/-- Both subsequence limits are explicit, so oscillation persists forever. -/
theorem alternating_limits :
    Tendsto (fun n => alternatingState (2*n)) atTop (𝓝 (1/3)) ∧
    Tendsto (fun n => alternatingState (2*n+1)) atTop (𝓝 (2/3)) := by
  have decay : Tendsto (fun n : ℕ => (1/4 : ℝ)^n) atTop (𝓝 0) :=
    tendsto_pow_atTop_nhds_zero_of_lt_one (by norm_num) (by norm_num)
  have even : Tendsto (fun n => alternatingState (2*n)) atTop (𝓝 (1/3)) := by
    simpa only [alternating_even_state, sub_zero] using
      ((tendsto_const_nhds (x := (1 : ℝ))).sub decay).div_const 3
  refine ⟨even, ?_⟩
  simpa only [even_step, show ((1/3 : ℝ) + 1)/2 = 2/3 by norm_num] using
    (even.add (tendsto_const_nhds (x := (1 : ℝ)))).div_const 2

theorem alternating_does_not_converge :
    ¬ ∃ l : ℝ, Tendsto alternatingState atTop (𝓝 l) := by
  rintro ⟨l, hl⟩
  have he : Tendsto (fun n : ℕ => 2*n) atTop atTop :=
    tendsto_atTop_mono (fun n => show id n ≤ 2*n by dsimp; omega) tendsto_id
  have ho : Tendsto (fun n : ℕ => 2*n+1) atTop atTop :=
    tendsto_atTop_mono (fun n => show id n ≤ 2*n+1 by dsimp; omega) tendsto_id
  have le := tendsto_nhds_unique (hl.comp he) alternating_limits.1
  have lo := tendsto_nhds_unique (hl.comp ho) alternating_limits.2
  linarith

/-- For an uninterrupted coordinate update with fixed momentum retention below
one and gains bounded away from zero, convergence of position forces convergence
of the incoming targets to the same limit. Gains may vary on every write. -/
theorem convergence_requires_target_limit (x v target k : ℕ → ℝ) {keep floor l : ℝ}
    (ha : keep < 1) (hf : 0 < floor) (hk : ∀ n, floor ≤ k n)
    (velocity : ∀ n, v (n+1) = nextVelocity (x n) (target n) (v n) keep)
    (position : ∀ n, x (n+1) = x n + k n * v (n+1))
    (hx : Tendsto x atTop (𝓝 l)) : Tendsto target atTop (𝓝 l) := by
  have diff : Tendsto (fun n => x (n+1) - x n) atTop (𝓝 0) := by
    simpa using ((tendsto_add_atTop_iff_nat 1).2 hx).sub hx
  have upper : Tendsto (fun n => |x (n+1) - x n| / floor) atTop (𝓝 0) := by
    simpa using diff.abs.div_const floor
  have bound (n : ℕ) : |v (n+1)| ≤ |x (n+1) - x n| / floor := by
    rw [show x (n+1) - x n = k n * v (n+1) by linarith [position n], abs_mul,
      abs_of_pos (hf.trans_le (hk n))]
    apply (le_div_iff₀ hf).2
    simpa [mul_comm] using mul_le_mul_of_nonneg_right (hk n) (abs_nonneg (v (n+1)))
  have hv' : Tendsto (fun n => v (n+1)) atTop (𝓝 0) :=
    (tendsto_zero_iff_abs_tendsto_zero (fun n : ℕ => v (n+1))).mpr
      (tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds upper
        (fun n => abs_nonneg (v (n+1))) bound)
  have hv : Tendsto v atTop (𝓝 0) := (tendsto_add_atTop_iff_nat 1).1 hv'
  have recover (n : ℕ) : x n + (v (n+1) - keep * v n) / (1-keep) = target n := by
    rw [velocity n, nextVelocity, add_sub_cancel_left, mul_div_cancel_left₀ _ (sub_pos.mpr ha).ne']
    ring
  have recovered : Tendsto (fun n => x n + (v (n+1) - keep * v n)/(1-keep)) atTop (𝓝 l) := by
    simpa using hx.add ((hv'.sub ((tendsto_const_nhds (x := keep)).mul hv)).div_const (1-keep))
  simpa only [recover] using recovered

/-- A strict loss, independent of read logits and tie breaking. Before the
third alternating write the old cue still strictly recalls 0. After it, the
same cue strictly recalls 1; its assigned target has always been 0. -/
theorem old_association_lost (before after : Fin 1 → ℝ) :
    let oldRead := readout before (fun _ => alternatingState 2)
    let newRead := readout after (fun _ => alternatingState 3)
    |oldRead - 0| < |oldRead - 1| ∧ |newRead - 1| < |newRead - 0| := by
  dsimp only
  rw [singleton_read, singleton_read]
  norm_num [alternatingState, alternatingTarget, abs_div]

/-- The default reader normalizes each centered query with an epsilon floor. -/
noncomputable def centeredDirection {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (eps : ℝ) (center q : E) : E :=
  (max ‖q - center‖ eps)⁻¹ • (q - center)

/-- Distinct positive multiples on a ray have identical normalized directions
once the shorter vector reaches the normalization floor. -/
theorem same_ray_direction {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (center u : E) {eps : ℝ} (he : 0 < eps) (hu : eps ≤ ‖u‖) :
    centeredDirection eps center (center + (2 : ℝ) • u) =
      centeredDirection eps center (center + u) := by
  have hp : 0 < ‖u‖ := he.trans_le hu
  have h₂ : ‖(2 : ℝ) • u‖ = 2 * ‖u‖ := by rw [norm_smul]; norm_num
  simp only [centeredDirection, add_sub_cancel_left, h₂, max_eq_left hu,
    max_eq_left (show eps ≤ 2 * ‖u‖ by linarith), smul_smul]
  congr 1
  field_simp

/-- Any fixed reader and deterministic decoder using only that direction must
give the same answer to these two cues, for any bank size or target space. -/
theorem same_ray_cannot_recall_both {E F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    [PseudoMetricSpace F] (decode : E → F) (center u : E) (a b : F)
    {eps : ℝ} (he : 0 < eps) (hu : eps ≤ ‖u‖) :
    let first := decode (centeredDirection eps center (center + u))
    let second := decode (centeredDirection eps center (center + (2 : ℝ) • u))
    ¬ (dist first a < dist first b ∧ dist second b < dist second a) := by
  dsimp only
  rw [same_ray_direction center u he hu]
  exact fun ⟨h₁, h₂⟩ => lt_asymm h₁ h₂

end Exp4.Dynamic
