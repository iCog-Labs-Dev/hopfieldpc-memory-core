import Experiment11.Nominations
import Experiment11.Examples
import Experiment11.Recall
import Experiment11.Hopfield
import Lean.Util.CollectAxioms

/-! Fail the default build if an Experiment 11 theorem transitively uses an axiom
outside Lean's standard classical foundations. This also catches proof placeholders. -/
open Lean in
run_cmd do
  let env ← getEnv
  let theorems := env.constants.toList.filter fun (name, ci) =>
    ci.isTheorem && (Name.mkSimple "Experiment11").isPrefixOf (privateToUserName name)
  if theorems.isEmpty then throwError "No Experiment 11 theorems found"
  let (_, state) := ((theorems.forM fun (name, _) => Lean.CollectAxioms.collect name).run env).run {}
  let allowed := [`propext, `Classical.choice, `Quot.sound]
  for ax in state.axioms do
    unless allowed.contains ax do throwError "Unexpected proof dependency: {ax}"
  logInfo m!"Audited {theorems.length} Experiment11 theorem declarations. Axioms: {state.axioms}"
