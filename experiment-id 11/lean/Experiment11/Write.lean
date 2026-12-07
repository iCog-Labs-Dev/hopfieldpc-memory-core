import Experiment11.Read
import GASS.Kalman

namespace Experiment11
open scoped BigOperators
noncomputable section

variable {I S : Type*} [Fintype I] [Fintype S] {d : ℕ}

def proposal (p : Vec d) (y : I → Vec d) (r : I → ℝ) (prior R : ℝ) : Vec d :=
  fun k => p k + GASS.posterior prior R (∑ i, r i) / R * ∑ i, r i * (y i k - p k)

def quadratic (p : Vec d) (y : I → Vec d) (r : I → ℝ) (prior R : ℝ) (z : Vec d) :=
  ∑ k, ((z k - p k)^2 / (2 * prior) + (∑ i, r i * (y i k - z k)^2) / (2 * R))

theorem proposal_minimizes (p : Vec d) (y : I → Vec d) (r : I → ℝ) {prior R : ℝ}
    (hp : 0 < prior) (hR : 0 < R) (hr : ∀ i, 0 ≤ r i) (z : Vec d)
    (hz : z ≠ proposal p y r prior R) :
    quadratic p y r prior R (proposal p y r prior R) < quadratic p y r prior R z := by
  let n := ∑ i, r i
  have hn : 0 ≤ n := Finset.sum_nonneg fun i _ => hr i
  have hA : 0 < 1 / prior + n / R := add_pos_of_pos_of_nonneg (by positivity) (div_nonneg hn hR.le)
  have eqn : proposal p y r prior R =
      fun k => (p k / prior + (∑ i, r i * y i k) / R) / (1 / prior + n / R) := by
    funext k
    have innovation : (∑ i, r i * (y i k - p k)) = (∑ i, r i * y i k) - n * p k := by
      simp only [mul_sub, Finset.sum_sub_distrib, n, Finset.sum_mul]
    unfold proposal GASS.posterior
    rw [innovation]
    change p k + (1 / (1 / prior + n / R)) / R * _ = _
    field_simp [hA.ne', hp.ne', hR.ne']
    ring
  rw [eqn] at hz ⊢
  exact GASS.kalman_vector_minimum r y p hp hR hr z hz

def trialCenters (p : S → Vec d) (P : S → ℝ) (y c : I → Vec d) (Q R : ℝ) (j : S) :=
  proposal (p j) y (fun i => evidence p y c R i j) (P j + Q) R

def trialVariance (p : S → Vec d) (P : S → ℝ) (y c : I → Vec d) (Q R : ℝ) (j : S) :=
  GASS.posterior (P j + Q) R (∑ i, evidence p y c R i j)

theorem variance_bounds [Nonempty S] (p : S → Vec d) (P : S → ℝ) (y c : I → Vec d)
    {Q R : ℝ} (hP : ∀ j, 0 < P j) (hQ : 0 ≤ Q) (hR : 0 < R) (j : S) :
    0 < trialVariance p P y c Q R j ∧ trialVariance p P y c Q R j ≤ P j + Q :=
  (GASS.gain_bounds (add_pos_of_pos_of_nonneg (hP j) hQ) hR (Finset.sum_nonneg
    fun i _ => (half_pos (add_pos (resp_pos p (y i) R j) (resp_pos p (c i) R j))).le)).2.2

/-- Ties condition on the measurement. Rejections retain predicted uncertainty. -/
def writeStep (p : S → Vec d) (P : S → ℝ) (y c : I → Vec d) (Q R : ℝ) :
    (S → Vec d) × (S → ℝ) :=
  let moved := trialCenters p P y c Q R
  if batchLoss moved y c R ≤ batchLoss p y c R then (moved, trialVariance p P y c Q R)
  else (p, fun j => P j + Q)

theorem write_loss_eq_min (p : S → Vec d) (P : S → ℝ) (y c : I → Vec d) (Q R : ℝ) :
    batchLoss (writeStep p P y c Q R).1 y c R =
      min (batchLoss (trialCenters p P y c Q R) y c R) (batchLoss p y c R) := by
  unfold writeStep
  dsimp only
  split <;> rename_i h
  · exact (min_eq_left h).symm
  · exact (min_eq_right (le_of_not_ge h)).symm

theorem write_variance_pos [Nonempty S] (p : S → Vec d) (P : S → ℝ) (y c : I → Vec d)
    {Q R : ℝ} (hP : ∀ j, 0 < P j) (hQ : 0 ≤ Q) (hR : 0 < R) (j : S) :
    0 < (writeStep p P y c Q R).2 j := by
  unfold writeStep
  dsimp only
  split
  · exact (variance_bounds p P y c hP hQ hR j).1
  · exact add_pos_of_pos_of_nonneg (hP j) hQ

def observed (p : S → Vec d) (y c : I → Vec d) (R : ℝ) :=
  (∑ i, ∑ j, evidence p y c R i j * distSq (y i) (p j)) / ((Fintype.card I : ℝ) * d)

theorem observed_nonneg [Nonempty S] (p : S → Vec d) (y c : I → Vec d) (R : ℝ) :
    0 ≤ observed p y c R := by
  apply div_nonneg _ (by positivity)
  exact Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ =>
    mul_nonneg (half_pos (add_pos (resp_pos p (y i) R j) (resp_pos p (c i) R j))).le
      (Finset.sum_nonneg fun _ _ => sq_nonneg _)

def nextR (floor prev obs : ℝ) (t : ℕ) :=
  max floor (prev + (1 / ((t : ℝ) + 1)) * (obs - prev))

theorem nextR_bounds (floor prev obs : ℝ) (t : ℕ) (hf : floor ≤ prev) :
    floor ≤ nextR floor prev obs t ∧ nextR floor prev obs t ≤ max prev obs := by
  refine ⟨le_max_left .., max_le (hf.trans (le_max_left ..)) ?_⟩
  have ha : 0 ≤ 1 / ((t : ℝ) + 1) := by positivity
  have hb : 1 / ((t : ℝ) + 1) ≤ 1 := (div_le_one (by positivity)).2 (by linarith [Nat.cast_nonneg (α := ℝ) t])
  rcases le_total obs prev with h | h
  · rw [max_eq_left h]
    linarith [mul_nonpos_of_nonneg_of_nonpos ha (sub_nonpos.mpr h)]
  · rw [max_eq_right h]
    linarith [mul_le_mul_of_nonneg_right hb (sub_nonneg.mpr h)]

/-- EMA of a measured per-coordinate squared encoder displacement. -/
def processEMA (β previous measured : ℝ) := (1 - β) * previous + β * measured

theorem processEMA_nonneg {β previous measured : ℝ} (hb : 0 ≤ β) (hb' : β ≤ 1)
    (hq : 0 ≤ previous) (hd : 0 ≤ measured) : 0 ≤ processEMA β previous measured :=
  add_nonneg (mul_nonneg (sub_nonneg.mpr hb') hq) (mul_nonneg hb hd)

def localProcessNoise (β previous : ℝ) (weight drift : I → ℝ) :=
  let mass := ∑ i, weight i
  if 0 < mass then processEMA β previous ((∑ i, weight i * drift i) / mass) else previous

theorem localProcessNoise_nonneg {β previous : ℝ} (weight drift : I → ℝ)
    (hb : 0 ≤ β) (hb' : β ≤ 1) (hq : 0 ≤ previous)
    (hw : ∀ i, 0 ≤ weight i) (hd : ∀ i, 0 ≤ drift i) :
    0 ≤ localProcessNoise β previous weight drift := by
  unfold localProcessNoise
  dsimp only
  split
  · rename_i hm
    exact processEMA_nonneg hb hb' hq (div_nonneg
      (Finset.sum_nonneg fun i _ => mul_nonneg (hw i) (hd i)) hm.le)
  · exact hq

/-- Increasing the predicted process variance increases the Kalman gain at positive mass. -/
theorem gain_increases_with_process_noise {P R n a b : ℝ} (hp : 0 < P) (hr : 0 < R)
    (hn : 0 < n) (ha : 0 ≤ a) (hab : a < b) :
    GASS.gain (P+a) R n < GASS.gain (P+b) R n := by
  have hb : 0 ≤ b := ha.trans hab.le
  unfold GASS.gain
  apply (div_lt_div_iff₀ (by positivity) (by positivity)).2
  nlinarith [mul_pos (mul_pos (sub_pos.mpr hab) hn) hr]

end
end Experiment11
