(* SPRINGBOARD LOGIC BOOK — Decision logic for the provenance-screened publishing layer *)
(* Runnable: wolframscript -file logic_book.wl   |   Pure documentation if Wolfram absent *)

(* Frame-496 gate constants, mirroring provenance-core/provenance.py *)
totalPositions = 729;  gate = 0.6847;  activeStates = 22;

qutritState[pos_Integer] := Module[{f = pos/(totalPositions - 1)},
  Which[f < gate/2, -1, f < gate, 0, True, 1]];

consolidatesQ[pos_Integer] := Module[{s = qutritState[pos]},
  s == 1 && Mod[pos, activeStates] == 0];

(* Decision tree: what the pegboard shows for a submitted work.
   Returns a typed decision, Jev-style: {action, confidence, reason} *)
decide[{ledgerExists_, hashVerified_, modelConf_, citedLineage_}] := Module[{},
  Which[
    ! ledgerExists,                          {"REJECT",  1.0, "no ledger entry"},
    ! hashVerified,                          {"TAMPER",  1.0, "hash mismatch - never render"},
    modelConf >= 0.85 && citedLineage >= 1,  {"APPROVE", modelConf, "calibrated pass"},
    modelConf >= 0.40,                       {"REVIEW",  modelConf, "escalate to human queue"},
    citedLineage >= 1,                       {"BRANCH",  modelConf, "deny now, cite-path issued"},
    True,                                    {"DENY",    modelConf, "no citable lineage"}]]

(* Demonstration rows: what is / what might be / what should be *)
demo = {
  {True,  True,  0.93, 3},  (* strong paper, lineage present  *)
  {True,  True,  0.60, 0},  (* interesting but uncited slop   *)
  {True,  False, 0.99, 5},  (* tampered mirror - must refuse  *)
  {False, True,  0.70, 1}   (* uncommitted - clerk says no    *)};

Scan[Print[# , " -> ", decide[#]] &, demo];

(* Consolidation check across the 729 positions: how many pegs can write checkpoints *)
active = Select[Range[0, totalPositions - 1], consolidatesQ];
Print["Active-state pegs: ", Length[active], " / ", totalPositions];
Print["First 10: ", Take[active, 10]];
