import Experiment11.Read

namespace Experiment11
open scoped BigOperators
noncomputable section

variable {d : ℕ} {S : Type*} [Fintype S]

/-- A sufficient certificate of improvement for one corrupted cue in hidden-state MSE. -/
theorem recover_better_than_bypass [Nonempty S] (p : S → Vec d) (q y : Vec d)
    (R : ℝ) (hd : 0 < d)
    (h : (∑ j, resp p q R j * distSq (p j) y) < distSq q y) :
    cueLoss p q y R < distSq q y / d := by
  apply div_lt_div_of_pos_right _ (Nat.cast_pos.mpr hd)
  apply lt_of_le_of_lt _ h
  unfold distSq
  simp_rw [Finset.mul_sum]
  rw [Finset.sum_comm (s := (Finset.univ : Finset S))]
  exact Finset.sum_le_sum fun k _ => read_error_bound p q y R k

/-- When two equally likely clean targets produce the same corrupted cue, a deterministic
read incurs at least a quarter of their squared separation per coordinate on average. -/
theorem ambiguous_cue_lower_bound (p : S → Vec d) (q a b : Vec d) (R : ℝ) (hd : 0 < d) :
    distSq a b / (4 * d) ≤ (cueLoss p q a R + cueLoss p q b R) / 2 := by
  have h : distSq a b ≤ 2 * (distSq (read p q R) a + distSq (read p q R) b) := by
    unfold distSq
    rw [← Finset.sum_add_distrib, Finset.mul_sum]
    exact Finset.sum_le_sum fun k _ => by
      nlinarith [sq_nonneg (2 * read p q R k - a k - b k)]
  unfold cueLoss
  have hd' : (0 : ℝ) < d := Nat.cast_pos.mpr hd
  rw [← add_div, div_div]
  apply (div_le_div_iff₀ (by positivity) (by positivity)).2
  nlinarith [mul_le_mul_of_nonneg_right h hd'.le]

/-- Prefix totals only include the reads recorded before each write, weighted by batch size. -/
def streamTotals : List (ℕ × ℝ) → ℕ × ℝ
  | [] => (0, 0)
  | (b, loss) :: xs => (b + (streamTotals xs).1, b * loss + (streamTotals xs).2)

def streamMean (batches : List (ℕ × ℝ)) :=
  (streamTotals batches).2 / (streamTotals batches).1

/-- Prepending the latest record to a nonempty history reduces the reported mean
exactly when its pre-write loss is smaller than the previous mean. -/
theorem stream_mean_decreases_iff (history : List (ℕ × ℝ)) (b : ℕ) (loss : ℝ)
    (hp : 0 < (streamTotals history).1) (hb : 0 < b) :
    streamMean ((b, loss) :: history) < streamMean history ↔ loss < streamMean history := by
  let n : ℝ := (streamTotals history).1
  let v : ℝ := (streamTotals history).2
  have hn : 0 < n := Nat.cast_pos.mpr hp
  have hw : 0 < (b : ℝ) := Nat.cast_pos.mpr hb
  change ((b : ℝ) * loss + v) / ((b + (streamTotals history).1 : ℕ) : ℝ) < v/n ↔ loss < v/n
  rw [Nat.cast_add]
  change ((b : ℝ) * loss + v) / ((b : ℝ) + n) < v/n ↔ loss < v/n
  rw [div_lt_div_iff₀ (add_pos hw hn) hn, lt_div_iff₀ hn]
  calc
    _ ↔ (b : ℝ) * (loss * n) < b * v := by constructor <;> intro h <;> linarith
    _ ↔ _ := mul_lt_mul_left hw

end
end Experiment11
