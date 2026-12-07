import Experiment11.Write

namespace Experiment11
open scoped BigOperators
noncomputable section

/-- One scalar state, represented in the same space as the general equations. -/
def scalar (x : ℝ) : Vec 1 := fun _ => x
def oneSlot (x : ℝ) : Unit → Vec 1 := fun _ => scalar x

theorem oneSlot_read (p : ℝ) (q : Vec 1) (R : ℝ) : read (oneSlot p) q R = scalar p :=
  singleton_read (scalar p) q R

theorem oneSlot_loss (p y c R : ℝ) :
    batchLoss (oneSlot p) (oneSlot y) (oneSlot c) R = (p - y)^2 := by
  simp [batchLoss, cueLoss, oneSlot_read, oneSlot, distSq, scalar]

private theorem single_resp (x q R : ℝ) : resp (oneSlot x) (scalar q) R () = 1 := by
  simpa using resp_sum (oneSlot x) (scalar q) R

theorem oneSlot_half_write :
    writeStep (oneSlot 0) (fun _ => 1) (oneSlot 1) (oneSlot 1) 0 1 =
      (oneSlot (1/2), fun _ => 1/2) := by
  have hm : trialCenters (oneSlot 0) (fun _ => 1) (oneSlot 1) (oneSlot 1) 0 1 = oneSlot (1/2) := by
    funext j k
    cases j
    norm_num [trialCenters, proposal, evidence, oneSlot, scalar, GASS.posterior,
      show resp (oneSlot 0) (scalar 1) 1 () = 1 from single_resp 0 1 1]
  have hv : trialVariance (oneSlot 0) (fun _ => 1) (oneSlot 1) (oneSlot 1) 0 1 = fun _ => 1/2 := by
    funext j
    cases j
    norm_num [trialVariance, evidence, oneSlot, scalar, GASS.posterior,
      show resp (oneSlot 0) (scalar 1) 1 () = 1 from single_resp 0 1 1]
  norm_num [writeStep, hm, hv, oneSlot_loss]

/-- A legal seeded one-slot bank learns 1, then sees 0. The actual pre-write mean is
5/8, strictly worse than 1/2 for the frozen bank. The adaptive bandwidth is included. -/
theorem accepted_write_can_worsen_stream :
    let old := oneSlot 0
    let y := oneSlot 1
    let updated := (writeStep old (fun _ => 1) y y 0 1).1
    let R' := nextR 1 1 (observed old y y 1) 1
    batchLoss updated y y 1 < batchLoss old y y 1 ∧
      (batchLoss old y y 1 + batchLoss updated old old R') / 2 = 5/8 ∧
      (batchLoss old y y 1 + batchLoss old old old 1) / 2 = 1/2 ∧ (1/2 : ℝ) < 5/8 := by
  dsimp only
  rw [oneSlot_half_write]
  norm_num [oneSlot_loss]

/-- Identity regression head, target 1, clean cue 1. Bypass error is zero.
The same detached feature has squared task error one on the memory path. -/
theorem clean_parity_counterexample :
    distSq (scalar 1) (scalar 1) = 0 ∧
      cueLoss (oneSlot 0) (scalar 1) (scalar 1) 1 = 1 := by
  norm_num [cueLoss, oneSlot_read, distSq, scalar]

/-- An active variance floor changes the running average, even after the estimate
leaves the floor. The successive pre-write residual estimates are 0 and 4. -/
theorem clipped_variance_differs_from_mean :
    nextR 1 1 0 1 = 1 ∧ nextR 1 (nextR 1 1 0 1) 4 2 = 2 ∧
      ((1 + 0 + 4) / 3 : ℝ) < 2 := by norm_num [nextR]

def twoSlots (a b : ℝ) : Fin 2 → Vec 1 := fun j => scalar (if j = 0 then a else b)

private theorem symmetric_resp (j : Fin 2) :
    resp (twoSlots (-1) 1) (scalar 0) 1 j = 1/2 := by
  fin_cases j <;>
    norm_num [resp, GASS.weight, GASS.partition, score, distSq, twoSlots, scalar,
      Fin.sum_univ_two] <;> field_simp <;> ring

private theorem two_loss_zero_target (p : Fin 2 → Vec 1) :
    batchLoss p (oneSlot 0) (oneSlot 0) 1 = (read p (scalar 0) 1 0)^2 := by
  simp [batchLoss, cueLoss, oneSlot, distSq, scalar]

/-- Different prior variances break the symmetry of two globally routed slots.
Each Kalman proposal minimizes its local quadratic, but the tied read becomes worse. -/
theorem raw_write_can_increase_loss :
    let p := twoSlots (-1) 1
    let P := fun j : Fin 2 => if j = 0 then (2 : ℝ) else 1/2
    let y := oneSlot 0
    let moved := trialCenters p P y y 0 1
    batchLoss p y y 1 = 0 ∧ 0 < batchLoss moved y y 1 ∧
      writeStep p P y y 0 1 = (p, P) := by
  intro p P y moved
  have he (j : Fin 2) :
      evidence (twoSlots (-1) 1) (oneSlot 0) (oneSlot 0) 1 () j = 1/2 := by
    change (resp (twoSlots (-1) 1) (scalar 0) 1 j +
      resp (twoSlots (-1) 1) (scalar 0) 1 j) / 2 = _
    rw [symmetric_resp]
    norm_num
  have hm : moved = twoSlots (-(1/2)) (4/5) := by
    funext j k
    fin_cases j <;>
      norm_num [moved, trialCenters, proposal, he, GASS.posterior, p, P, y, oneSlot, twoSlots, scalar]
  have hold : batchLoss p y y 1 = 0 := by
    rw [two_loss_zero_target]
    norm_num [p, read, Fin.sum_univ_two, symmetric_resp, twoSlots, scalar]
  have hread : 0 < read (twoSlots (-(1/2)) (4/5)) (scalar 0) 1 0 := by
    let m := twoSlots (-(1/2)) (4/5)
    let Z := GASS.partition (fun j => score (scalar 0) (m j) 1)
    have hZ : 0 < Z := GASS.partition_pos (fun _ => Real.exp_pos _)
    have h0 : score (scalar 0) (m 0) 1 = Real.exp (-(1/8)) := by
      norm_num [score, distSq, m, twoSlots, scalar]
    have h1 : score (scalar 0) (m 1) 1 = Real.exp (-(8/25)) := by
      norm_num [score, distSq, m, twoSlots, scalar]
    have leftBound : Real.exp (-(1/8)) ≤ 1 := Real.exp_le_one_iff.mpr (by norm_num)
    have rightBound := Real.add_one_le_exp (-(8/25))
    change 0 < ∑ j, score (scalar 0) (m j) 1 / Z * m j 0
    rw [Fin.sum_univ_two, h0, h1]
    change 0 < _ / Z * (-(1/2)) + _ / Z * (4/5)
    rw [div_mul_eq_mul_div, div_mul_eq_mul_div, ← add_div]
    apply div_pos _ hZ
    linarith
  have hnew : 0 < batchLoss moved y y 1 := by
    rw [hm, two_loss_zero_target]
    exact sq_pos_of_pos hread
  refine ⟨hold, hnew, ?_⟩
  have hreject : ¬ batchLoss moved y y 1 ≤ batchLoss p y y 1 := by linarith
  change (if batchLoss moved y y 1 ≤ batchLoss p y y 1 then _ else _) = _
  simp [hreject]

end
end Experiment11
