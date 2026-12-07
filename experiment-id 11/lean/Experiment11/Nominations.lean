import Experiment11.Structure

namespace Experiment11
noncomputable section

variable {d B : ℕ}

def best? {X K : Type*} [LinearOrder K] (key : X → K) : List X → Option X
  | [] => none
  | x :: xs => some (best key x xs)

theorem best?_exists_of_mem {X K : Type*} [LinearOrder K] (key : X → K) {xs : List X}
    {x : X} (h : x ∈ xs) : ∃ z, best? key xs = some z := by
  cases xs with
  | nil => simp at h
  | cons a rest => exact ⟨_, rfl⟩

theorem best?_spec {X K : Type*} [LinearOrder K] (key : X → K) (xs : List X) (x : X)
    (h : best? key xs = some x) : x ∈ xs ∧ ∀ z ∈ xs, key x ≤ key z := by
  cases xs with
  | nil => simp [best?] at h
  | cons a rest =>
    simp only [best?, Option.some.injEq] at h
    subst x
    exact best_spec key a rest

def viewError (layout : Layout d) (y c : Fin B → Vec d) (R : ℝ) (i : Fin B) :=
  (cueLoss layout.centers (y i) (y i) R + cueLoss layout.centers (c i) (y i) R) / 2

def seedIndex (layout : Layout d) (y c : Fin B → Vec d) (R : ℝ) :=
  best? (fun i => -(viewError layout y c R i)) (List.finRange B)

theorem seed_exists (layout : Layout d) (y c : Fin B → Vec d) (R : ℝ) (hB : 0 < B) :
    ∃ i, seedIndex layout y c R = some i :=
  best?_exists_of_mem _ (List.mem_finRange (⟨0, hB⟩ : Fin B))

theorem seed_has_greatest_error (layout : Layout d) (y c : Fin B → Vec d) (R : ℝ)
    (i : Fin B) (h : seedIndex layout y c R = some i) (j : Fin B) :
    viewError layout y c R j ≤ viewError layout y c R i := by
  have hm := (best?_spec _ _ _ h).2 j (by simp)
  exact neg_le_neg_iff.mp hm

def pairs (n : ℕ) := (List.finRange n).flatMap fun i =>
  ((List.finRange n).filter (fun j => decide (i < j))).map (fun j => (i, j))

theorem mem_pairs {n : ℕ} (i j : Fin n) : (i, j) ∈ pairs n ↔ i < j := by
  simp [pairs]

def closest (layout : Layout d) :=
  best? (fun ij => distSq (layout.centers ij.1) (layout.centers ij.2)) (pairs layout.size)

theorem closest_exists (layout : Layout d) (h : 1 < layout.size) :
    ∃ ij, closest layout = some ij := by
  let a : Fin layout.size := ⟨0, by omega⟩
  let b : Fin layout.size := ⟨1, h⟩
  exact best?_exists_of_mem _ ((mem_pairs a b).mpr (show (0 : ℕ) < 1 by decide))

theorem closest_pair_spec (layout : Layout d) {a b : Fin layout.size}
    (h : closest layout = some (a,b)) :
    a < b ∧ ∀ i j : Fin layout.size, i < j →
      distSq (layout.centers a) (layout.centers b) ≤ distSq (layout.centers i) (layout.centers j) := by
  obtain ⟨hin, hlo⟩ := best?_spec _ _ _ h
  exact ⟨(mem_pairs ..).mp hin, fun i j hij => hlo (i,j) ((mem_pairs ..).mpr hij)⟩

def fromVectors (xs : List (Vec d)) : Layout d := ⟨xs.length, xs.get⟩
def midpoint (a b : Vec d) : Vec d := fun k => (a k + b k) / 2

/-- Index order defines nomination order within each action. Keep is supplied separately
by selectLayout. The seed comes from the previous nomination batch. -/
def nominate (layout : Layout d) (cap : ℕ) (seed : Vec d) : List (Layout d) := Id.run do
  let ids := List.finRange layout.size
  let p := layout.centers
  let spawn := if layout.size < cap then [fromVectors (ids.map p ++ [seed])] else []
  let prune := if 1 < layout.size then ids.map (fun i =>
    fromVectors ((ids.filter (fun j => j != i)).map p)) else []
  let replace := if layout.size = cap then ids.map (fun i =>
    fromVectors (ids.map (fun j => if j = i then seed else p j))) else []
  match closest layout with
  | none => return spawn ++ prune ++ replace
  | some (i,j) =>
    let rest := (ids.filter (fun k => k != i && k != j)).map p
    let merged := rest ++ [midpoint (p i) (p j)]
    let mergeAdd := if layout.size = cap then [fromVectors (merged ++ [seed])] else []
    return spawn ++ prune ++ [fromVectors merged] ++ replace ++ mergeAdd

/-- Even with a new seed and a capacity of one, the only proposed transaction is
a single-slot replacement. The incumbent is independently available to selection. -/
theorem nominations_at_one_slot (p seed : Vec d) :
    nominate (⟨1, fun _ => p⟩ : Layout d) 1 seed = [fromVectors [seed]] := by
  rfl

/-- At the cap the two-slot case exercises both prunes, merge, both replacements,
and merge-and-add. Each candidate's actual contents and ordering are checked. -/
theorem nominations_at_two_slots (p : Fin 2 → Vec d) (seed : Vec d) :
    nominate ⟨2, p⟩ 2 seed =
      [fromVectors [p 1], fromVectors [p 0], fromVectors [midpoint (p 0) (p 1)],
       fromVectors [seed, p 1], fromVectors [p 0, seed],
       fromVectors [midpoint (p 0) (p 1), seed]] := by rfl

theorem nominations_below_cap (p : Fin 2 → Vec d) (seed : Vec d) :
    nominate ⟨2, p⟩ 3 seed =
      [fromVectors [p 0, p 1, seed], fromVectors [p 1], fromVectors [p 0],
       fromVectors [midpoint (p 0) (p 1)]] := by rfl

end
end Experiment11
