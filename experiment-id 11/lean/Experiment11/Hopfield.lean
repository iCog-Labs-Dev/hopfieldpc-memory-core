import Experiment11.Read

namespace Experiment11
open scoped BigOperators
noncomputable section

variable {S : Type*} [Fintype S] {d : ℕ}

def dotScore (q v : Vec d) : ℝ := ∑ k, q k * v k
def squaredNorm (v : Vec d) : ℝ := ∑ k, (v k)^2

def hopfieldResp (p : S → Vec d) (q : Vec d) (β : ℝ) (logPrior : S → ℝ) :=
  GASS.weight (fun j => Real.exp (β * dotScore q (p j) + logPrior j))

private theorem common_factor (a : S → ℝ) {c : ℝ} (hc : c ≠ 0) (j : S) :
    GASS.weight (fun s => c * a s) j = GASS.weight a j := by
  unfold GASS.weight GASS.partition
  rw [← Finset.mul_sum]
  exact mul_div_mul_left _ _ hc

/-- The Gaussian read uses Hopfield logits with a slot-dependent squared-norm correction. -/
theorem gaussian_eq_corrected_hopfield (p : S → Vec d) (q : Vec d) {R : ℝ} (hr : 0 < R) (j : S) :
    resp p q R j = hopfieldResp p q R⁻¹ (fun s => -squaredNorm (p s) / (2 * R)) j := by
  have expand (v : Vec d) : distSq q v = squaredNorm q - 2 * dotScore q v + squaredNorm v := by
    unfold distSq squaredNorm dotScore
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun k _ => by ring
  have factor (s : S) : score q (p s) R = Real.exp (-squaredNorm q / (2 * R)) *
      Real.exp (R⁻¹ * dotScore q (p s) + -squaredNorm (p s) / (2 * R)) := by
    rw [← Real.exp_add]
    unfold score
    congr 1
    rw [expand]
    field_simp [hr.ne']
    ring
  unfold resp hopfieldResp
  simp_rw [factor]
  exact common_factor _ (Real.exp_ne_zero _) _

/-- When slot norms agree, the correction cancels even for unnormalized stored values. -/
theorem equal_norm_gaussian_eq_plain_hopfield (p : S → Vec d) (q : Vec d) {R c : ℝ}
    (hr : 0 < R) (hc : ∀ s, squaredNorm (p s) = c) (j : S) :
    resp p q R j = hopfieldResp p q R⁻¹ (fun _ => 0) j := by
  rw [gaussian_eq_corrected_hopfield p q hr]
  unfold hopfieldResp
  simp only [hc, add_zero, Real.exp_add]
  simp_rw [mul_comm _ (Real.exp (-c / (2 * R)))]
  exact common_factor _ (Real.exp_ne_zero _) _

end
end Experiment11
