import Experiment11.Write
import Mathlib.Data.Prod.Lex

namespace Experiment11
open scoped BigOperators
noncomputable section

variable {d : ℕ}

def mass {S : Type*} [Fintype S] (p : S → Vec d) (q : Vec d) (R : ℝ) :=
  ∑ j, score q (p j) R
def moment {S : Type*} [Fintype S] (p : S → Vec d) (q : Vec d) (R : ℝ) (k : Fin d) :=
  ∑ j, score q (p j) R * p j k

theorem read_ratio {S : Type*} [Fintype S] (p : S → Vec d) (q : Vec d) (R : ℝ) (k : Fin d) :
    read p q R k = moment p q R k / mass p q R := by
  unfold read resp GASS.weight GASS.partition moment mass
  rw [Finset.sum_div]
  exact Finset.sum_congr rfl fun j _ => by ring

/-- Sum types label slot occurrences, so equal-valued prototypes retain their multiplicity.
Survivors, removals, and additions may each be empty. The new bank must be nonempty. -/
theorem edit_read {S D A : Type*} [Fintype S] [Fintype D] [Fintype A] [Nonempty (S ⊕ A)]
    (s : S → Vec d) (del : D → Vec d) (add : A → Vec d) (q : Vec d) (R : ℝ) (k : Fin d) :
    let old := Sum.elim s del
    let newBank := Sum.elim s add
    let Z := mass old q R - mass del q R + mass add q R
    0 < Z ∧ read newBank q R k =
      (moment old q R k - moment del q R k + moment add q R k) / Z := by
  dsimp only
  have hZ : 0 < mass (Sum.elim s add) q R := GASS.partition_pos (fun _ => Real.exp_pos _)
  simpa [read_ratio, mass, moment, Fintype.sum_sum_type] using hZ

structure Layout (d : ℕ) where
  size : ℕ
  centers : Fin size → Vec d

variable {I : Type*} [Fintype I]

def rank (y c : I → Vec d) (R : ℝ) (b : Layout d) : ℝ ×ₗ ℕ :=
  toLex (batchLoss b.centers y c R, b.size)

/-- Earliest candidate wins equal ranks. The incumbent heads the candidate list. -/
def best {X K : Type*} [LinearOrder K] (key : X → K) (first : X) : List X → X
  | [] => first
  | x :: xs =>
    let rest := best key x xs
    if key rest < key first then rest else first

theorem best_spec {X K : Type*} [LinearOrder K] (key : X → K) (first : X) (xs : List X) :
    best key first xs ∈ first :: xs ∧ ∀ b ∈ first :: xs, key (best key first xs) ≤ key b := by
  induction xs generalizing first with
  | nil => simp [best]
  | cons x xs ih =>
    obtain ⟨hm, hlo⟩ := ih x
    simp only [best]
    split <;> rename_i h
    · refine ⟨List.mem_cons_of_mem first hm, ?_⟩
      intro b hb
      rcases List.mem_cons.mp hb with rfl | hb
      · exact h.le
      · exact hlo b hb
    · refine ⟨List.mem_cons_self, ?_⟩
      intro b hb
      rcases List.mem_cons.mp hb with rfl | hb
      · exact le_rfl
      · exact (le_of_not_gt h).trans (hlo b hb)

theorem best_keeps_first_on_tie {X K : Type*} [LinearOrder K] (key : X → K)
    (first : X) (xs : List X) (h : ∀ b ∈ xs, key first ≤ key b) : best key first xs = first := by
  cases xs with
  | nil => rfl
  | cons x xs =>
    simp only [best]
    exact if_neg (not_lt.mpr (h _ (best_spec key x xs).1))

def feasible (cap : ℕ) (b : Layout d) : Prop := 1 ≤ b.size ∧ b.size ≤ cap
instance (cap : ℕ) (b : Layout d) : Decidable (feasible cap b) :=
  inferInstanceAs (Decidable (1 ≤ b.size ∧ b.size ≤ cap))

def selectLayout (y c : I → Vec d) (R : ℝ) (cap : ℕ) (keep : Layout d) (trials : List (Layout d)) :=
  best (rank y c R) keep (trials.filter (fun b => decide (feasible cap b)))

theorem selection_spec (y c : I → Vec d) (R : ℝ) (cap : ℕ) (keep : Layout d)
    (trials : List (Layout d)) (hk : feasible cap keep) :
    let chosen := selectLayout y c R cap keep trials
    feasible cap chosen ∧ chosen ∈ keep :: trials ∧
      ∀ b ∈ keep :: trials, feasible cap b →
        batchLoss chosen.centers y c R ≤ batchLoss b.centers y c R ∧
        (batchLoss chosen.centers y c R = batchLoss b.centers y c R → chosen.size ≤ b.size) := by
  intro chosen
  let eligible := trials.filter (fun b => decide (feasible cap b))
  obtain ⟨hm, hlo⟩ := best_spec (rank y c R) keep eligible
  change chosen ∈ keep :: eligible at hm
  have mem (b : Layout d) : b ∈ eligible ↔ b ∈ trials ∧ feasible cap b := by simp [eligible]
  have facts : feasible cap chosen ∧ chosen ∈ keep :: trials := by
    rcases List.mem_cons.mp hm with he | he
    · rw [he]; exact ⟨hk, List.mem_cons_self⟩
    · exact ⟨((mem _).mp he).2, List.mem_cons_of_mem _ ((mem _).mp he).1⟩
  refine ⟨facts.1, facts.2, ?_⟩
  intro b hb hf
  have he : b ∈ keep :: eligible := by
    rcases List.mem_cons.mp hb with rfl | hm'
    · exact List.mem_cons_self
    · exact List.mem_cons_of_mem _ ((mem _).mpr ⟨hm', hf⟩)
  exact Prod.Lex.toLex_le_toLex'.mp (hlo b he)

/-- Structural selection and the guarded write together, with routing recomputed at fixed R. -/
theorem step_loss_le_keep (y c : I → Vec d) (Q R : ℝ) (cap : ℕ) (keep : Layout d)
    (trials : List (Layout d)) (hk : feasible cap keep) :
    let b := selectLayout y c R cap keep trials
    ∀ P : Fin b.size → ℝ,
      batchLoss (writeStep b.centers P y c Q R).1 y c R ≤ batchLoss keep.centers y c R := by
  intro b P
  rw [write_loss_eq_min]
  exact (min_le_right ..).trans (((selection_spec y c R cap keep trials hk).2.2 keep
    List.mem_cons_self hk).1)

end
end Experiment11
