import GASS.Mixture

namespace Experiment11
open scoped BigOperators
noncomputable section

abbrev Vec (d : ℕ) := Fin d → ℝ

def distSq {d : ℕ} (q p : Vec d) : ℝ := ∑ k, (q k - p k)^2
def score {d : ℕ} (q p : Vec d) (R : ℝ) := Real.exp (-distSq q p / (2 * R))

variable {S I : Type*} [Fintype S] [Fintype I] {d : ℕ}

def resp (p : S → Vec d) (q : Vec d) (R : ℝ) :=
  GASS.weight (fun j => score q (p j) R)

def read (p : S → Vec d) (q : Vec d) (R : ℝ) : Vec d :=
  fun k => ∑ j, resp p q R j * p j k

def cueLoss (p : S → Vec d) (q y : Vec d) (R : ℝ) :=
  distSq (read p q R) y / d

def batchLoss (p : S → Vec d) (y corrupt : I → Vec d) (R : ℝ) :=
  (∑ i, (cueLoss p (y i) (y i) R + cueLoss p (corrupt i) (y i) R) / 2) / Fintype.card I

def evidence (p : S → Vec d) (y corrupt : I → Vec d) (R : ℝ) (i : I) (j : S) :=
  (resp p (y i) R j + resp p (corrupt i) R j) / 2

theorem resp_sum [Nonempty S] (p : S → Vec d) (q : Vec d) (R : ℝ) :
    ∑ j, resp p q R j = 1 :=
  GASS.weights_sum (fun _ => Real.exp_pos _)

theorem resp_pos [Nonempty S] (p : S → Vec d) (q : Vec d) (R : ℝ) (j : S) :
    0 < resp p q R j :=
  div_pos (Real.exp_pos _) (GASS.partition_pos (fun _ => Real.exp_pos _))

theorem total_evidence [Nonempty S] (p : S → Vec d) (y c : I → Vec d) (R : ℝ) :
    (∑ j, ∑ i, evidence p y c R i j) = (Fintype.card I : ℝ) := by
  rw [Finset.sum_comm]
  simp [evidence, ← Finset.sum_div, Finset.sum_add_distrib, resp_sum]

/-- Dispersion around the target splits into read error and dispersion around the read. -/
theorem read_variance_identity [Nonempty S] (p : S → Vec d) (q y : Vec d) (R : ℝ) (k : Fin d) :
    ∑ j, resp p q R j * (p j k - y k)^2 =
      (read p q R k - y k)^2 + ∑ j, resp p q R j * (p j k - read p q R k)^2 := by
  let m := read p q R k
  have expand (z : ℝ) : (∑ j, resp p q R j * (p j k - z)^2) =
      (∑ j, resp p q R j * (p j k)^2) - m * (2*z) + z^2 := by
    change _ = _ - (∑ j, resp p q R j * p j k) * (2*z) + z^2
    conv_rhs => rw [← one_mul (z^2), ← resp_sum p q R]
    rw [Finset.sum_mul, Finset.sum_mul, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun j _ => by ring
  rw [expand, expand]
  change _ = (m - y k)^2 + (_ - m * (2*m) + m^2)
  ring

theorem read_error_bound [Nonempty S] (p : S → Vec d) (q y : Vec d) (R : ℝ) (k : Fin d) :
    (read p q R k - y k)^2 ≤ ∑ j, resp p q R j * (p j k - y k)^2 := by
  rw [read_variance_identity]
  exact le_add_of_nonneg_right (Finset.sum_nonneg fun j _ =>
    mul_nonneg (resp_pos p q R j).le (sq_nonneg _))

theorem singleton_read (v q : Vec d) (R : ℝ) :
    read (fun _ : Unit => v) q R = v := by
  funext k
  have h := resp_sum (fun _ : Unit => v) q R
  simp [read, show resp (fun _ : Unit => v) q R () = 1 by simpa using h]

end
end Experiment11
