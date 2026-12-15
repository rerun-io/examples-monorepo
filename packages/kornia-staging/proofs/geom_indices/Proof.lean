module
prelude
public import Expected
import Anneal.MirWp.Reflection
import Init.Data.Int.Pow
import Init.RCases
import Init.Tactics
import Init.Omega
import Init.ByCases
import Init.Data.Nat.Div.Lemmas
import Init.Data.Nat.Bitwise.Lemmas

namespace Proof
open Trusted.MirAst Trusted.MirSemantics Anneal.MirWp Spec

-- Factor a binary instruction at the point where the symbolic operands
-- first meet. All other rvalues are concrete or copies.
noncomputable def rhs (ts : List MirTy) (ls : List LocalSlot) (m : MemoryState)
    (ty : MirTy) (r : Rvalue) (v : Val) (k : List LocalSlot → MemoryState → Prop) : Prop :=
  match r with
  | .binaryOp op a b =>
    match evalPrimitiveOperand ts ls m a with
    | .ok (x, ls', m') =>
      match evalPrimitiveOperand ts ls' m' b with
      | .ok (y, ls'', m'') => evalBinOp op x y = .ok v ∧ k ls'' m''
      | _ => False
    | _ => False
  | _ =>
    match evalRvalue ts ls m ty r with
    | .ok (x, ls', m') => x = v ∧ k ls' m'
    | _ => False

theorem rhs_ok {ts ls m ty r v k} (h : rhs ts ls m ty r v k) :
    ∃ l n, evalRvalue ts ls m ty r = .ok (v,l,n) ∧ k l n := by
  unfold rhs at h
  split at h
  · split at h
    · split at h
      · refine ⟨_, _, ?_, h.2⟩
        simp only [evalRvalue, *, h.1]
      · cases h
    · cases h
  · split at h
    · have hv := h.1; subst v
      exact ⟨_, _, by assumption, h.2⟩
    · cases h

noncomputable def assign (body : Body) (f : FrameState) (m : MemoryState)
    (cm : CallerMemory) (dst : Place) (r : Rvalue) (v : Val) (k : State → Prop) : Prop :=
  match dst.projection.isEmpty, Trusted.MirSemantics.getElem? body.locals dst.localId with
  | true, some ty =>
    rhs body.locals f.locals m ty r v fun ls n =>
      checkVal v ty = true ∧
      match Trusted.MirSemantics.getElem? ls dst.localId,
          setElem? ls dst.localId (.immediate (some v)) with
      | some (.immediate _), some after =>
        k ⟨[{f with stmtIdx := f.stmtIdx + 1, locals := after}], cm, n⟩
      | _, _ => False
  | _, _ => False

theorem assign_ok {b f m cm d r v k} (h : assign b f m cm d r v k) :
    ∃ s, evalStatement b f m cm (.assign d r) = .step s ∧ k s := by
  unfold assign at h
  split at h
  · obtain ⟨ls,n,he,hv,hk⟩ := rhs_ok h
    split at hk
    · refine ⟨_, ?_, hk⟩
      simp only [evalStatement, *, writePlace, Bool.not_true, Bool.false_eq_true, ite_false]
    · cases hk
  · cases h

-- An assignment trace supplies each written value. Storage changes,
-- control flow, assertions and returns use the original step function.
def plainStep (r : StepResult State TerminalOut) (o : TerminalOut) (vs : List Val) (k : State → Prop) : Prop :=
  match r with
  | .done v => v = o ∧ vs = []
  | .step t => k t
  | .fault _ => False

noncomputable def dispatch (p : Program) (out : TerminalOut) (s : State) (vs : List Val) (k : State → List Val → Prop) : Prop :=
    match s.frames, vs with
    | [f], v :: tail =>
      match activeFrameBody p f with
      | some b =>
        match Trusted.MirSemantics.getElem? b.basicBlocks f.blockIdx with
        | some bb =>
          match Trusted.MirSemantics.getElem? bb.statements f.stmtIdx with
          | some (.assign d r) => assign b f s.mem s.callerMem d r v (fun t => k t tail)
          | _ => plainStep (evalStep p 0 s) out vs (fun t => k t vs)
        | _ => plainStep (evalStep p 0 s) out vs (fun t => k t vs)
      | _ => plainStep (evalStep p 0 s) out vs (fun t => k t vs)
    | _, _ => plainStep (evalStep p 0 s) out vs (fun t => k t vs)

noncomputable def trace (p : Program) (out : TerminalOut) : Nat → State → List Val → Prop
  | 0, _, _ => False
  | n+1, s, vs => dispatch p out s vs (trace p out n)

theorem sound {p out n s vs} (h : trace p out n s vs) :
    execState p n s (fun o => o = out) := by
  induction n generalizing s vs with
  | zero => cases h
  | succ n ih =>
    have plain (a : match evalStep p 0 s with
        | .done o => o = out ∧ vs = []
        | .step t => trace p out n t vs
        | .fault _ => False) : execState p (n+1) s (fun o => o = out) := by
      rw [execState, execOutcomeState, Anneal.Framework.StepWp.execStepOutcome,
        Anneal.Framework.StepWp.execStepPred_succ_iff]
      cases e : evalStep p 0 s <;> rw [e] at a
      · exact ih a
      · exact a.1
      · cases a
    rw [trace] at h
    unfold dispatch at h
    split at h
    · split at h
      · split at h
        · split at h
          · obtain ⟨t,ht,rest⟩ := assign_ok h
            rw [execState, execOutcomeState, Anneal.Framework.StepWp.execStepOutcome,
              Anneal.Framework.StepWp.execStepPred_succ_iff]
            have st : evalStep p 0 s = .step t := by
              simp only [evalStep, *, attachCallers]
            rw [st]
            exact ih rest
          · exact plain h
        · exact plain h
      · exact plain h
    · exact plain h

abbrev prog := Captured.program

theorem start {i args v} (b : Body) (vs : List Val)
    (hb : Trusted.MirSemantics.getElem? prog.bodies i = some b)
    (ha : BodyStaticAdmitted (entryProgForBody prog i) b = true)
    (hv : ValidEntryArgs b args)
    (run : trace (entryProgForBody prog i) (.returned ⟨v,⟨[]⟩⟩) 80
      (mkState 0 0 (initLocalsLoop b args 0 b.locals) i) vs) :
    Returns prog i args v := by
  have ex : execProg (entryProgForBody prog i) 80 {args}
      (fun o => o = .returned ⟨v,⟨[]⟩⟩) := by
    unfold execProg
    rw [initState_eq_ok hb ha hv]
    exact sound run
  have ⟨post, term, _, ret, eq⟩ := wellFormed_and_spec_of_wp_base _ _ _ _ (wpProg_of_execProg ex)
  exact ⟨post, term, eq ▸ ret⟩

theorem bits {x : Nat} (h : x < limit) : (BitVec.ofNat 128 x).toNat = x :=
  Nat.mod_eq_of_lt (Nat.lt_trans h (by decide : limit < 2^128))

theorem small {x : Nat} (h : x < limit) :
    (BitVec.ofNat 128 x).toNat < intWidthModulus .isize := by rw [bits h]; exact h

theorem valid {x : Nat} (h : x < limit) : checkVal (word x) (.int .isize false) = true :=
  checkVal_scalar_of_toNat_lt (small h)

theorem decode {x : Nat} (h : x < limit) :
    decodeScalar ⟨.isize,false,BitVec.ofNat 128 x⟩ = Int.ofNat x := by
  rw [decodeScalar_unsigned_of_lt (small h), bits h]

theorem pack {x : Nat} (h : x < limit) :
    truncateBits .isize (bvOfInt 128 (Int.ofNat x)) = BitVec.ofNat 128 x := by
  apply bitVec_eq_of_toNat_eq
  rw [truncateBits_bvOfInt_ofNat_toNat, bits h]
  exact Nat.mod_eq_of_lt h

theorem divide {x y : Nat} (a : x < limit) (b : y < limit) (hy : 0 < y) :
    evalBinOp .div (word x) (word y) = .ok (word (x/y)) := by
  dsimp only [word, evalBinOp]
  rw [decode a, decode b]
  cases y with
  | zero => cases hy
  | succ y =>
    dsimp only [evalArithOp]
    rw [ite_bool_false (b := BinOp.div.isShift) rfl, ite_bool_false (b := (!(IntWidth.isize.beq .isize && false == false))) rfl, ite_bool_false (b := (true && Int.ofNat (y+1) == 0)) rfl, ite_bool_false (b := (false && true && _)) rfl, truncateScalar_unsigned_eq]
    dsimp only
    rw [ite_bool_false (b := (_ && BinOp.div.isUnchecked)) (Bool.and_false _)]
    change Except.ok (Val.scalar ⟨.isize,false,truncateBits .isize
      (bvOfInt 128 (Int.ofNat (x/(y+1))))⟩) = _
    rw [pack (Nat.lt_of_le_of_lt (Nat.div_le_self _ _) a)]

theorem remainder {x y : Nat} (a : x < limit) (b : y < limit) (hy : 0 < y) :
    evalBinOp .rem (word x) (word y) = .ok (word (x%y)) := by
  dsimp only [word, evalBinOp]
  rw [decode a, decode b]
  cases y with
  | zero => cases hy
  | succ y =>
    dsimp only [evalArithOp]
    rw [ite_bool_false (b := BinOp.rem.isShift) rfl, ite_bool_false (b := (!(IntWidth.isize.beq .isize && false == false))) rfl, ite_bool_false (b := (true && Int.ofNat (y+1) == 0)) rfl, ite_bool_false (b := (false && true && _)) rfl, truncateScalar_unsigned_eq]
    dsimp only
    rw [ite_bool_false (b := (_ && BinOp.rem.isUnchecked)) (Bool.and_false _)]
    change Except.ok (Val.scalar ⟨.isize,false,truncateBits .isize
      (bvOfInt 128 (Int.ofNat (x%(y+1))))⟩) = _
    rw [pack (Nat.lt_of_le_of_lt (Nat.mod_le _ _) a)]

theorem sub {x y : Nat} (a : x < limit) (b : y < limit) (h : y ≤ x) :
    evalBinOp .sub (word x) (word y) = .ok (word (x-y)) := by
  rw [word, word, evalBinOp_sub_unsigned_eq _ (small a) (small b), bits a, bits b]
  have eq : Nat.mod (x + (intWidthModulus .isize - y)) (intWidthModulus .isize) = x-y := by
    change (x + (limit - y)) % limit = x-y
    rw [show x + (limit-y) = x-y+limit by omega, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
  rw [eq]; rfl

theorem add {x y : Nat} (a : x < limit) (b : y < limit) :
    evalBinOp .add (word x) (word y) = .ok (word ((x + y) % limit)) := by
  rw [word, word, evalBinOp_add_unsigned_eq _ (small a) (small b), bits a, bits b]; rfl

theorem mul {x y : Nat} (a : x < limit) (b : y < limit) :
    evalBinOp .mul (word x) (word y) = .ok (word ((x * y) % limit)) := by
  rw [word, word, evalBinOp_mul_unsigned_eq _ (small a) (small b), bits a, bits b]; rfl

theorem shift {x y : Nat} (a : x < limit) (b : y < limit) (h : y < 64) :
    evalBinOp .shr (word x) (word y) = .ok (word (x / 2^y)) := by
  rw [word, word, evalBinOp_shr_unsigned_eq _ _ (small a) (small b), bits a, bits b]
  change Except.ok (Val.scalar ⟨.isize,false,BitVec.ofNat 128 (x >>> (y % 64))⟩) = _
  rw [Nat.mod_eq_of_lt h, Nat.shiftRight_eq_div_pow]; rfl

theorem eqZero {x : Nat} (a : x < limit) {v : Bool} (hv : v = true ↔ x = 0) :
    evalBinOp .eq (word x) (word 0) = .ok (.bool v) := by
  dsimp only [word, evalBinOp]
  rw [decode a, decode (x := 0) (by decide)]
  cases v <;> cases x <;> first | rfl | simp at hv

theorem cmp_lt {x y : Nat} (a : x < limit) (b : y < limit)
    {v : Bool} (hv : v = true ↔ x < y) :
    evalBinOp .lt (word x) (word y) = .ok (.bool v) := by
  dsimp only [word, evalBinOp]
  rw [decode a, decode b]
  change Except.ok (Val.bool (decide ((x : Int) < (y : Int)))) = _
  have e : decide ((x : Int) < (y : Int)) = v := by
    cases v <;> simp at hv
    · apply decide_eq_false; omega
    · apply decide_eq_true; omega
  rw [e]

theorem cmp_le {x y : Nat} (a : x < limit) (b : y < limit)
    {v : Bool} (hv : v = true ↔ x ≤ y) :
    evalBinOp .le (word x) (word y) = .ok (.bool v) := by
  dsimp only [word, evalBinOp]
  rw [decode a, decode b]
  change Except.ok (Val.bool (decide ((x : Int) ≤ (y : Int)))) = _
  have e : decide ((x : Int) ≤ (y : Int)) = v := by
    cases v <;> simp at hv
    · apply decide_eq_false; omega
    · apply decide_eq_true; omega
  rw [e]

theorem cmp_ge {x y : Nat} (a : x < limit) (b : y < limit)
    {v : Bool} (hv : v = true ↔ x ≥ y) :
    evalBinOp .ge (word x) (word y) = .ok (.bool v) := by
  dsimp only [word, evalBinOp]
  rw [decode a, decode b]
  change Except.ok (Val.bool (decide ((x : Int) ≥ (y : Int)))) = _
  have e : decide ((x : Int) ≥ (y : Int)) = v := by
    cases v <;> simp at hv
    · apply decide_eq_false; omega
    · apply decide_eq_true; omega
  rw [e]

theorem cmp_gt {x y : Nat} (a : x < limit) (b : y < limit)
    {v : Bool} (hv : v = true ↔ x > y) :
    evalBinOp .gt (word x) (word y) = .ok (.bool v) := by
  dsimp only [word, evalBinOp]
  rw [decode a, decode b]
  change Except.ok (Val.bool (decide ((x : Int) > (y : Int)))) = _
  have e : decide ((x : Int) > (y : Int)) = v := by
    cases v <;> simp at hv
    · apply decide_eq_false; omega
    · apply decide_eq_true; omega
  rw [e]
theorem cell_grid_cells_0 (w c : Nat) (hw : w < limit) (hc : c < limit)
    (_e0 : c = 0) :
    Returns prog 0 [word w, word c] (word 0) := by
  refine start Captured.body_0
    [word c, .bool true, word 0] rfl rfl ?_ ?_
  · change (checkVal (word w) (.int .isize false) && (checkVal (word c) (.int .isize false) && true)) = true
    rw [valid hw, valid hc]; rfl
  · exact ⟨rfl, (valid (x := c) hc),
      (eqZero hc (by simp <;> omega)), rfl,
      rfl, rfl, rfl, rfl⟩

theorem cell_grid_cells_1 (w c : Nat) (hw : w < limit) (hc : c < limit)
    (_e0 : ¬ (c = 0)) :
    Returns prog 0 [word w, word c] (word (w / c)) := by
  refine start Captured.body_0
    [word c, .bool false, word w, word c, .bool false, word (w / c)] rfl rfl ?_ ?_
  · change (checkVal (word w) (.int .isize false) && (checkVal (word c) (.int .isize false) && true)) = true
    rw [valid hw, valid hc]; rfl
  · exact ⟨rfl, (valid (x := c) hc),
      (eqZero hc (by simp <;> omega)), rfl,
      rfl, (valid (x := w) hw),
      rfl, (valid (x := c) hc),
      (eqZero hc (by simp <;> omega)), rfl,
      (divide (x := w) (y := c) hw hc (by omega)), (valid (x := (w / c)) (Nat.lt_of_le_of_lt (Nat.div_le_self _ _) hw)), rfl, rfl⟩

theorem cell_grid_cells (w c : Nat) (hw : w < limit) (hc : c < limit) :
    Returns prog 0 [word w, word c] (if c = 0 then (word 0) else (word (w / c))) := by
  repeat' first
    | split
    | exact cell_grid_cells_0 w c hw hc (by assumption)
    | exact cell_grid_cells_1 w c hw hc (by assumption)

theorem cell_grid_x_start_0 (w c : Nat) (hw : w < limit) (hc : c < limit)
    (_e0 : c = 0) :
    Returns prog 1 [word w, word c] (word 0) := by
  refine start Captured.body_1
    [word c, .bool true, word 0] rfl rfl ?_ ?_
  · change (checkVal (word w) (.int .isize false) && (checkVal (word c) (.int .isize false) && true)) = true
    rw [valid hw, valid hc]; rfl
  · exact ⟨rfl, (valid (x := c) hc),
      (eqZero hc (by simp <;> omega)), rfl,
      rfl, rfl, rfl, rfl⟩

theorem cell_grid_x_start_1 (w c : Nat) (hw : w < limit) (hc : c < limit)
    (_e0 : ¬ (c = 0)) :
    Returns prog 1 [word w, word c] (word ((w % c) / 2)) := by
  refine start Captured.body_1
    [word c, .bool false, word w, word c, .bool false, word (w % c), .bool false, word ((w % c) / 2)] rfl rfl ?_ ?_
  · change (checkVal (word w) (.int .isize false) && (checkVal (word c) (.int .isize false) && true)) = true
    rw [valid hw, valid hc]; rfl
  · exact ⟨rfl, (valid (x := c) hc),
      (eqZero hc (by simp <;> omega)), rfl,
      rfl, (valid (x := w) hw),
      rfl, (valid (x := c) hc),
      (eqZero hc (by simp <;> omega)), rfl,
      (remainder (x := w) (y := c) hw hc (by omega)), (valid (x := (w % c)) (Nat.lt_of_le_of_lt (Nat.mod_le _ _) hw)),
      rfl, rfl,
      (divide (x := (w % c)) (y := 2) (Nat.lt_of_le_of_lt (Nat.mod_le _ _) hw) (by decide) (by omega)), (valid (x := ((w % c) / 2)) (Nat.lt_of_le_of_lt (Nat.div_le_self _ _) (Nat.lt_of_le_of_lt (Nat.mod_le _ _) hw))), rfl, rfl⟩

theorem cell_grid_x_start (w c : Nat) (hw : w < limit) (hc : c < limit) :
    Returns prog 1 [word w, word c] (if c = 0 then (word 0) else (word ((w % c) / 2))) := by
  repeat' first
    | split
    | exact cell_grid_x_start_0 w c hw hc (by assumption)
    | exact cell_grid_x_start_1 w c hw hc (by assumption)

theorem cell_pixel_in_bounds_0 (w c j x : Nat) (hw : w < limit) (hc : c < limit) (hj : j < limit) (hx : x < limit)
    (_e0 : x < c) :
    Returns prog 2 [word w, word c, word j, word x] (.bool (decide (j < (w / c)))) := by
  refine start Captured.body_2
    [word x, word c, .bool true, word j, word w, word c, .bool false, word (w / c), .bool (decide (j < (w / c)))] rfl rfl ?_ ?_
  · change (checkVal (word w) (.int .isize false) && (checkVal (word c) (.int .isize false) && (checkVal (word j) (.int .isize false) && (checkVal (word x) (.int .isize false) && true)))) = true
    rw [valid hw, valid hc, valid hj, valid hx]; rfl
  · exact ⟨rfl, (valid (x := x) hx),
      rfl, (valid (x := c) hc),
      (cmp_lt (x := x) (y := c) hx hc (by simp <;> omega)), rfl,
      rfl, (valid (x := j) hj),
      rfl, (valid (x := w) hw),
      rfl, (valid (x := c) hc),
      (eqZero hc (by simp <;> omega)), rfl,
      (divide (x := w) (y := c) hw hc (by omega)), (valid (x := (w / c)) (Nat.lt_of_le_of_lt (Nat.div_le_self _ _) hw)),
      (cmp_lt (x := j) (y := (w / c)) hj (Nat.lt_of_le_of_lt (Nat.div_le_self _ _) hw) (by simp)), rfl, rfl, rfl⟩

theorem cell_pixel_in_bounds_1 (w c j x : Nat) (hw : w < limit) (hc : c < limit) (hj : j < limit) (hx : x < limit)
    (_e0 : ¬ (x < c)) :
    Returns prog 2 [word w, word c, word j, word x] (.bool false) := by
  refine start Captured.body_2
    [word x, word c, .bool false, .bool false] rfl rfl ?_ ?_
  · change (checkVal (word w) (.int .isize false) && (checkVal (word c) (.int .isize false) && (checkVal (word j) (.int .isize false) && (checkVal (word x) (.int .isize false) && true)))) = true
    rw [valid hw, valid hc, valid hj, valid hx]; rfl
  · exact ⟨rfl, (valid (x := x) hx),
      rfl, (valid (x := c) hc),
      (cmp_lt (x := x) (y := c) hx hc (by simp <;> omega)), rfl,
      rfl, rfl, rfl, rfl⟩

theorem cell_pixel_in_bounds (w c j x : Nat) (hw : w < limit) (hc : c < limit) (hj : j < limit) (hx : x < limit) :
    Returns prog 2 [word w, word c, word j, word x] (if x < c then (.bool (decide (j < (w / c)))) else (.bool false)) := by
  repeat' first
    | split
    | exact cell_pixel_in_bounds_0 w c j x hw hc hj hx (by assumption)
    | exact cell_pixel_in_bounds_1 w c j x hw hc hj hx (by assumption)

theorem fast_cell_score_buf_rows_0 (c : Nat) (hc : c < limit)
    (_e0 : c < 6) :
    Returns prog 3 [word c] (word 0) := by
  refine start Captured.body_3
    [word c, .bool true, word 0] rfl rfl ?_ ?_
  · change (checkVal (word c) (.int .isize false) && true) = true
    rw [valid hc]; rfl
  · exact ⟨rfl, (valid (x := c) hc),
      (cmp_lt (x := c) (y := 6) hc (by decide) (by simp <;> omega)), rfl,
      rfl, rfl, rfl, rfl⟩

theorem fast_cell_score_buf_rows_1 (c : Nat) (hc : c < limit)
    (_e0 : ¬ (c < 6))
    (_e1 : c ≤ 48) :
    Returns prog 3 [word c] (word (c - 6)) := by
  refine start Captured.body_3
    [word c, .bool false, word c, .bool true, word c, word (c - 6)] rfl rfl ?_ ?_
  · change (checkVal (word c) (.int .isize false) && true) = true
    rw [valid hc]; rfl
  · exact ⟨rfl, (valid (x := c) hc),
      (cmp_lt (x := c) (y := 6) hc (by decide) (by simp <;> omega)), rfl,
      rfl, (valid (x := c) hc),
      (cmp_le (x := c) (y := 48) hc (by decide) (by simp <;> omega)), rfl,
      rfl, (valid (x := c) hc),
      (sub (x := c) (y := 6) hc (by decide) (by omega)), (valid (x := (c - 6)) (Nat.lt_of_le_of_lt (Nat.sub_le _ _) hc)), rfl, rfl⟩

theorem fast_cell_score_buf_rows_2 (c : Nat) (hc : c < limit)
    (_e0 : ¬ (c < 6))
    (_e1 : ¬ (c ≤ 48)) :
    Returns prog 3 [word c] (word ((c - 3) / 2)) := by
  refine start Captured.body_3
    [word c, .bool false, word c, .bool false, word c, word (c - 3), .bool false, word ((c - 3) / 2)] rfl rfl ?_ ?_
  · change (checkVal (word c) (.int .isize false) && true) = true
    rw [valid hc]; rfl
  · exact ⟨rfl, (valid (x := c) hc),
      (cmp_lt (x := c) (y := 6) hc (by decide) (by simp <;> omega)), rfl,
      rfl, (valid (x := c) hc),
      (cmp_le (x := c) (y := 48) hc (by decide) (by simp <;> omega)), rfl,
      rfl, (valid (x := c) hc),
      (sub (x := c) (y := 3) hc (by decide) (by omega)), (valid (x := (c - 3)) (Nat.lt_of_le_of_lt (Nat.sub_le _ _) hc)),
      rfl, rfl,
      (divide (x := (c - 3)) (y := 2) (Nat.lt_of_le_of_lt (Nat.sub_le _ _) hc) (by decide) (by omega)), (valid (x := ((c - 3) / 2)) (Nat.lt_of_le_of_lt (Nat.div_le_self _ _) (Nat.lt_of_le_of_lt (Nat.sub_le _ _) hc))), rfl, rfl⟩

theorem fast_cell_score_buf_rows (c : Nat) (hc : c < limit) :
    Returns prog 3 [word c] (if c < 6 then (word 0) else (if c ≤ 48 then (word (c - 6)) else (word ((c - 3) / 2)))) := by
  repeat' first
    | split
    | exact fast_cell_score_buf_rows_0 c hc (by assumption)
    | exact fast_cell_score_buf_rows_1 c hc (by assumption) (by assumption)
    | exact fast_cell_score_buf_rows_2 c hc (by assumption) (by assumption)

theorem fast_cell_score_slot_0 (y w x : Nat) (hy : y < limit) (hw : w < limit) (hx : x < limit) :
    Returns prog 4 [word y, word w, word x] (word ((((y * w) % limit) + x) % limit)) := by
  refine start Captured.body_4
    [word y, word w, word ((y * w) % limit), word x, word ((((y * w) % limit) + x) % limit)] rfl rfl ?_ ?_
  · change (checkVal (word y) (.int .isize false) && (checkVal (word w) (.int .isize false) && (checkVal (word x) (.int .isize false) && true))) = true
    rw [valid hy, valid hw, valid hx]; rfl
  · exact ⟨rfl, (valid (x := y) hy),
      rfl, (valid (x := w) hw),
      (mul (x := y) (y := w) hy hw), (valid (x := ((y * w) % limit)) (Nat.mod_lt _ (by decide : 0 < limit))),
      rfl, (valid (x := x) hx),
      (add (x := ((y * w) % limit)) (y := x) (Nat.mod_lt _ (by decide : 0 < limit)) hx), (valid (x := ((((y * w) % limit) + x) % limit)) (Nat.mod_lt _ (by decide : 0 < limit))), rfl, rfl⟩

theorem fast_cell_score_slot (y w x : Nat) (hy : y < limit) (hw : w < limit) (hx : x < limit) :
    Returns prog 4 [word y, word w, word x] (word ((((y * w) % limit) + x) % limit)) := by
  repeat' first
    | split
    | exact fast_cell_score_slot_0 y w x hy hw hx

theorem fast_cell_strip_rows_0 (c : Nat) (hc : c < limit)
    (_e0 : c < 6) :
    Returns prog 5 [word c] (word 0) := by
  refine start Captured.body_5
    [word c, .bool true, word 0] rfl rfl ?_ ?_
  · change (checkVal (word c) (.int .isize false) && true) = true
    rw [valid hc]; rfl
  · exact ⟨rfl, (valid (x := c) hc),
      (cmp_lt (x := c) (y := 6) hc (by decide) (by simp <;> omega)), rfl,
      rfl, rfl, rfl, rfl⟩

theorem fast_cell_strip_rows_1 (c : Nat) (hc : c < limit)
    (_e0 : ¬ (c < 6))
    (_e1 : c ≤ 48) :
    Returns prog 5 [word c] (word (c - 6)) := by
  refine start Captured.body_5
    [word c, .bool false, word c, .bool true, word c, word (c - 6)] rfl rfl ?_ ?_
  · change (checkVal (word c) (.int .isize false) && true) = true
    rw [valid hc]; rfl
  · exact ⟨rfl, (valid (x := c) hc),
      (cmp_lt (x := c) (y := 6) hc (by decide) (by simp <;> omega)), rfl,
      rfl, (valid (x := c) hc),
      (cmp_le (x := c) (y := 48) hc (by decide) (by simp <;> omega)), rfl,
      rfl, (valid (x := c) hc),
      (sub (x := c) (y := 6) hc (by decide) (by omega)), (valid (x := (c - 6)) (Nat.lt_of_le_of_lt (Nat.sub_le _ _) hc)), rfl, rfl⟩

theorem fast_cell_strip_rows_2 (c : Nat) (hc : c < limit)
    (_e0 : ¬ (c < 6))
    (_e1 : ¬ (c ≤ 48)) :
    Returns prog 5 [word c] (word ((c - 5) / 2)) := by
  refine start Captured.body_5
    [word c, .bool false, word c, .bool false, word c, word (c - 5), .bool false, word ((c - 5) / 2)] rfl rfl ?_ ?_
  · change (checkVal (word c) (.int .isize false) && true) = true
    rw [valid hc]; rfl
  · exact ⟨rfl, (valid (x := c) hc),
      (cmp_lt (x := c) (y := 6) hc (by decide) (by simp <;> omega)), rfl,
      rfl, (valid (x := c) hc),
      (cmp_le (x := c) (y := 48) hc (by decide) (by simp <;> omega)), rfl,
      rfl, (valid (x := c) hc),
      (sub (x := c) (y := 5) hc (by decide) (by omega)), (valid (x := (c - 5)) (Nat.lt_of_le_of_lt (Nat.sub_le _ _) hc)),
      rfl, rfl,
      (divide (x := (c - 5)) (y := 2) (Nat.lt_of_le_of_lt (Nat.sub_le _ _) hc) (by decide) (by omega)), (valid (x := ((c - 5) / 2)) (Nat.lt_of_le_of_lt (Nat.div_le_self _ _) (Nat.lt_of_le_of_lt (Nat.sub_le _ _) hc))), rfl, rfl⟩

theorem fast_cell_strip_rows (c : Nat) (hc : c < limit) :
    Returns prog 5 [word c] (if c < 6 then (word 0) else (if c ≤ 48 then (word (c - 6)) else (word ((c - 5) / 2)))) := by
  repeat' first
    | split
    | exact fast_cell_strip_rows_0 c hc (by assumption)
    | exact fast_cell_strip_rows_1 c hc (by assumption) (by assumption)
    | exact fast_cell_strip_rows_2 c hc (by assumption) (by assumption)

theorem onewait_budget_safe_0 (cap s : Nat) (hcap : cap < limit) (hs : s < limit)
    (_e0 : s < cap) :
    Returns prog 6 [word cap, word s] (word (cap - s)) := by
  refine start Captured.body_6
    [word s, word cap, .bool true, word cap, word s, word (cap - s)] rfl rfl ?_ ?_
  · change (checkVal (word cap) (.int .isize false) && (checkVal (word s) (.int .isize false) && true)) = true
    rw [valid hcap, valid hs]; rfl
  · exact ⟨rfl, (valid (x := s) hs),
      rfl, (valid (x := cap) hcap),
      (cmp_lt (x := s) (y := cap) hs hcap (by simp <;> omega)), rfl,
      rfl, (valid (x := cap) hcap),
      rfl, (valid (x := s) hs),
      (sub (x := cap) (y := s) hcap hs (by omega)), (valid (x := (cap - s)) (Nat.lt_of_le_of_lt (Nat.sub_le _ _) hcap)), rfl, rfl⟩

theorem onewait_budget_safe_1 (cap s : Nat) (hcap : cap < limit) (hs : s < limit)
    (_e0 : ¬ (s < cap)) :
    Returns prog 6 [word cap, word s] (word 0) := by
  refine start Captured.body_6
    [word s, word cap, .bool false, word 0] rfl rfl ?_ ?_
  · change (checkVal (word cap) (.int .isize false) && (checkVal (word s) (.int .isize false) && true)) = true
    rw [valid hcap, valid hs]; rfl
  · exact ⟨rfl, (valid (x := s) hs),
      rfl, (valid (x := cap) hcap),
      (cmp_lt (x := s) (y := cap) hs hcap (by simp <;> omega)), rfl,
      rfl, rfl, rfl, rfl⟩

theorem onewait_budget_safe (cap s : Nat) (hcap : cap < limit) (hs : s < limit) :
    Returns prog 6 [word cap, word s] (if s < cap then (word (cap - s)) else (word 0)) := by
  repeat' first
    | split
    | exact onewait_budget_safe_0 cap s hcap hs (by assumption)
    | exact onewait_budget_safe_1 cap s hcap hs (by assumption)

theorem pyramid_level_fits_0 (w h l : Nat) (hw : w < limit) (hh : h < limit) (hl : l < limit)
    (_e0 : l = 0) :
    Returns prog 7 [word w, word h, word l] (.bool true) := by
  refine start Captured.body_7
    [word l, .bool true, .bool true] rfl rfl ?_ ?_
  · change (checkVal (word w) (.int .isize false) && (checkVal (word h) (.int .isize false) && (checkVal (word l) (.int .isize false) && true))) = true
    rw [valid hw, valid hh, valid hl]; rfl
  · exact ⟨rfl, (valid (x := l) hl),
      (eqZero hl (by simp <;> omega)), rfl,
      rfl, rfl, rfl, rfl⟩

theorem pyramid_level_fits_1 (w h l : Nat) (hw : w < limit) (hh : h < limit) (hl : l < limit)
    (_e0 : ¬ (l = 0))
    (_e1 : l ≥ 64) :
    Returns prog 7 [word w, word h, word l] (.bool false) := by
  refine start Captured.body_7
    [word l, .bool false, .unit, word l, word 64, .bool true, .bool false] rfl rfl ?_ ?_
  · change (checkVal (word w) (.int .isize false) && (checkVal (word h) (.int .isize false) && (checkVal (word l) (.int .isize false) && true))) = true
    rw [valid hw, valid hh, valid hl]; rfl
  · exact ⟨rfl, (valid (x := l) hl),
      (eqZero hl (by simp <;> omega)), rfl,
      rfl, rfl,
      rfl, (valid (x := l) hl),
      rfl, rfl,
      (cmp_ge (x := l) (y := 64) hl (by decide) (by simp <;> omega)), rfl,
      rfl, rfl, rfl, rfl⟩

theorem pyramid_level_fits_2 (w h l : Nat) (hw : w < limit) (hh : h < limit) (hl : l < limit)
    (_e0 : ¬ (l = 0))
    (_e1 : ¬ (l ≥ 64)) :
    Returns prog 7 [word w, word h, word l] (.bool ((decide ((w / 2^ (l - 1)) ≥ 3)) && (decide ((h / 2^ (l - 1)) ≥ 3)))) := by
  refine start Captured.body_7
    [word l, .bool false, .unit, word l, word 64, .bool false, .unit, word l, word (l - 1), word w, word (l - 1), word (w / 2^ (l - 1)), .bool (decide ((w / 2^ (l - 1)) ≥ 3)), word h, word (l - 1), word (h / 2^ (l - 1)), .bool (decide ((h / 2^ (l - 1)) ≥ 3)), .bool ((decide ((w / 2^ (l - 1)) ≥ 3)) && (decide ((h / 2^ (l - 1)) ≥ 3)))] rfl rfl ?_ ?_
  · change (checkVal (word w) (.int .isize false) && (checkVal (word h) (.int .isize false) && (checkVal (word l) (.int .isize false) && true))) = true
    rw [valid hw, valid hh, valid hl]; rfl
  · exact ⟨rfl, (valid (x := l) hl),
      (eqZero hl (by simp <;> omega)), rfl,
      rfl, rfl,
      rfl, (valid (x := l) hl),
      rfl, rfl,
      (cmp_ge (x := l) (y := 64) hl (by decide) (by simp <;> omega)), rfl,
      rfl, rfl,
      rfl, (valid (x := l) hl),
      (sub (x := l) (y := 1) hl (by decide) (by omega)), (valid (x := (l - 1)) (Nat.lt_of_le_of_lt (Nat.sub_le _ _) hl)),
      rfl, (valid (x := w) hw),
      rfl, (valid (x := (l - 1)) (Nat.lt_of_le_of_lt (Nat.sub_le _ _) hl)),
      (shift (x := w) (y := (l - 1)) hw (Nat.lt_of_le_of_lt (Nat.sub_le _ _) hl) (by omega)), (valid (x := (w / 2^ (l - 1))) (Nat.lt_of_le_of_lt (Nat.div_le_self _ _) hw)),
      (cmp_ge (x := (w / 2^ (l - 1))) (y := 3) (Nat.lt_of_le_of_lt (Nat.div_le_self _ _) hw) (by decide) (by simp)), rfl,
      rfl, (valid (x := h) hh),
      rfl, (valid (x := (l - 1)) (Nat.lt_of_le_of_lt (Nat.sub_le _ _) hl)),
      (shift (x := h) (y := (l - 1)) hh (Nat.lt_of_le_of_lt (Nat.sub_le _ _) hl) (by omega)), (valid (x := (h / 2^ (l - 1))) (Nat.lt_of_le_of_lt (Nat.div_le_self _ _) hh)),
      (cmp_ge (x := (h / 2^ (l - 1))) (y := 3) (Nat.lt_of_le_of_lt (Nat.div_le_self _ _) hh) (by decide) (by simp)), rfl,
      rfl, rfl, rfl, rfl⟩

theorem pyramid_level_fits (w h l : Nat) (hw : w < limit) (hh : h < limit) (hl : l < limit) :
    Returns prog 7 [word w, word h, word l] (if l = 0 then (.bool true) else (if l ≥ 64 then (.bool false) else (.bool ((decide ((w / 2^ (l - 1)) ≥ 3)) && (decide ((h / 2^ (l - 1)) ≥ 3)))))) := by
  repeat' first
    | split
    | exact pyramid_level_fits_0 w h l hw hh hl (by assumption)
    | exact pyramid_level_fits_1 w h l hw hh hl (by assumption) (by assumption)
    | exact pyramid_level_fits_2 w h l hw hh hl (by assumption) (by assumption)

theorem pyramid_next_dim_0 (d : Nat) (hd : d < limit) :
    Returns prog 8 [word d] (word (d / 2)) := by
  refine start Captured.body_8
    [word d, .bool false, word (d / 2)] rfl rfl ?_ ?_
  · change (checkVal (word d) (.int .isize false) && true) = true
    rw [valid hd]; rfl
  · exact ⟨rfl, (valid (x := d) hd),
      rfl, rfl,
      (divide (x := d) (y := 2) hd (by decide) (by omega)), (valid (x := (d / 2)) (Nat.lt_of_le_of_lt (Nat.div_le_self _ _) hd)), rfl, rfl⟩

theorem pyramid_next_dim (d : Nat) (hd : d < limit) :
    Returns prog 8 [word d] (word (d / 2)) := by
  repeat' first
    | split
    | exact pyramid_next_dim_0 d hd

theorem reflect101_composed_0 (raw h : Nat) (hraw : raw < limit) (hh : h < limit)
    (_e0 : raw < 2)
    (_e1 : (2 - raw) < h) :
    Returns prog 9 [word raw, word h] (word (2 - raw)) := by
  refine start Captured.body_9
    [word raw, .bool true, word raw, word (2 - raw), word (2 - raw), word h, .bool true, word (2 - raw)] rfl rfl ?_ ?_
  · change (checkVal (word raw) (.int .isize false) && (checkVal (word h) (.int .isize false) && true)) = true
    rw [valid hraw, valid hh]; rfl
  · exact ⟨rfl, (valid (x := raw) hraw),
      (cmp_lt (x := raw) (y := 2) hraw (by decide) (by simp <;> omega)), rfl,
      rfl, (valid (x := raw) hraw),
      (sub (x := 2) (y := raw) (by decide) hraw (by omega)), (valid (x := (2 - raw)) (Nat.lt_of_le_of_lt (Nat.sub_le _ _) (by decide))),
      rfl, (valid (x := (2 - raw)) (Nat.lt_of_le_of_lt (Nat.sub_le _ _) (by decide))),
      rfl, (valid (x := h) hh),
      (cmp_lt (x := (2 - raw)) (y := h) (Nat.lt_of_le_of_lt (Nat.sub_le _ _) (by decide)) hh (by simp <;> omega)), rfl,
      rfl, (valid (x := (2 - raw)) (Nat.lt_of_le_of_lt (Nat.sub_le _ _) (by decide))), rfl, rfl⟩

theorem reflect101_composed_1 (raw h : Nat) (hraw : raw < limit) (hh : h < limit)
    (_e0 : raw < 2)
    (_e1 : ¬ ((2 - raw) < h))
    (_e2 : h ≥ 2) :
    Returns prog 9 [word raw, word h] (word (h - 2)) := by
  refine start Captured.body_9
    [word raw, .bool true, word raw, word (2 - raw), word (2 - raw), word h, .bool false, word h, .bool true, word h, word (h - 2)] rfl rfl ?_ ?_
  · change (checkVal (word raw) (.int .isize false) && (checkVal (word h) (.int .isize false) && true)) = true
    rw [valid hraw, valid hh]; rfl
  · exact ⟨rfl, (valid (x := raw) hraw),
      (cmp_lt (x := raw) (y := 2) hraw (by decide) (by simp <;> omega)), rfl,
      rfl, (valid (x := raw) hraw),
      (sub (x := 2) (y := raw) (by decide) hraw (by omega)), (valid (x := (2 - raw)) (Nat.lt_of_le_of_lt (Nat.sub_le _ _) (by decide))),
      rfl, (valid (x := (2 - raw)) (Nat.lt_of_le_of_lt (Nat.sub_le _ _) (by decide))),
      rfl, (valid (x := h) hh),
      (cmp_lt (x := (2 - raw)) (y := h) (Nat.lt_of_le_of_lt (Nat.sub_le _ _) (by decide)) hh (by simp <;> omega)), rfl,
      rfl, (valid (x := h) hh),
      (cmp_ge (x := h) (y := 2) hh (by decide) (by simp <;> omega)), rfl,
      rfl, (valid (x := h) hh),
      (sub (x := h) (y := 2) hh (by decide) (by omega)), (valid (x := (h - 2)) (Nat.lt_of_le_of_lt (Nat.sub_le _ _) hh)), rfl, rfl⟩

theorem reflect101_composed_2 (raw h : Nat) (hraw : raw < limit) (hh : h < limit)
    (_e0 : raw < 2)
    (_e1 : ¬ ((2 - raw) < h))
    (_e2 : ¬ (h ≥ 2)) :
    Returns prog 9 [word raw, word h] (word 0) := by
  refine start Captured.body_9
    [word raw, .bool true, word raw, word (2 - raw), word (2 - raw), word h, .bool false, word h, .bool false, word 0] rfl rfl ?_ ?_
  · change (checkVal (word raw) (.int .isize false) && (checkVal (word h) (.int .isize false) && true)) = true
    rw [valid hraw, valid hh]; rfl
  · exact ⟨rfl, (valid (x := raw) hraw),
      (cmp_lt (x := raw) (y := 2) hraw (by decide) (by simp <;> omega)), rfl,
      rfl, (valid (x := raw) hraw),
      (sub (x := 2) (y := raw) (by decide) hraw (by omega)), (valid (x := (2 - raw)) (Nat.lt_of_le_of_lt (Nat.sub_le _ _) (by decide))),
      rfl, (valid (x := (2 - raw)) (Nat.lt_of_le_of_lt (Nat.sub_le _ _) (by decide))),
      rfl, (valid (x := h) hh),
      (cmp_lt (x := (2 - raw)) (y := h) (Nat.lt_of_le_of_lt (Nat.sub_le _ _) (by decide)) hh (by simp <;> omega)), rfl,
      rfl, (valid (x := h) hh),
      (cmp_ge (x := h) (y := 2) hh (by decide) (by simp <;> omega)), rfl,
      rfl, rfl, rfl, rfl⟩

theorem reflect101_composed_3 (raw h : Nat) (hraw : raw < limit) (hh : h < limit)
    (_e0 : ¬ (raw < 2))
    (_e1 : (raw - 2) < h) :
    Returns prog 9 [word raw, word h] (word (raw - 2)) := by
  refine start Captured.body_9
    [word raw, .bool false, word raw, word (raw - 2), word (raw - 2), word h, .bool true, word (raw - 2)] rfl rfl ?_ ?_
  · change (checkVal (word raw) (.int .isize false) && (checkVal (word h) (.int .isize false) && true)) = true
    rw [valid hraw, valid hh]; rfl
  · exact ⟨rfl, (valid (x := raw) hraw),
      (cmp_lt (x := raw) (y := 2) hraw (by decide) (by simp <;> omega)), rfl,
      rfl, (valid (x := raw) hraw),
      (sub (x := raw) (y := 2) hraw (by decide) (by omega)), (valid (x := (raw - 2)) (Nat.lt_of_le_of_lt (Nat.sub_le _ _) hraw)),
      rfl, (valid (x := (raw - 2)) (Nat.lt_of_le_of_lt (Nat.sub_le _ _) hraw)),
      rfl, (valid (x := h) hh),
      (cmp_lt (x := (raw - 2)) (y := h) (Nat.lt_of_le_of_lt (Nat.sub_le _ _) hraw) hh (by simp <;> omega)), rfl,
      rfl, (valid (x := (raw - 2)) (Nat.lt_of_le_of_lt (Nat.sub_le _ _) hraw)), rfl, rfl⟩

theorem reflect101_composed_4 (raw h : Nat) (hraw : raw < limit) (hh : h < limit)
    (_e0 : ¬ (raw < 2))
    (_e1 : ¬ ((raw - 2) < h))
    (_e2 : h ≥ 2) :
    Returns prog 9 [word raw, word h] (word (h - 2)) := by
  refine start Captured.body_9
    [word raw, .bool false, word raw, word (raw - 2), word (raw - 2), word h, .bool false, word h, .bool true, word h, word (h - 2)] rfl rfl ?_ ?_
  · change (checkVal (word raw) (.int .isize false) && (checkVal (word h) (.int .isize false) && true)) = true
    rw [valid hraw, valid hh]; rfl
  · exact ⟨rfl, (valid (x := raw) hraw),
      (cmp_lt (x := raw) (y := 2) hraw (by decide) (by simp <;> omega)), rfl,
      rfl, (valid (x := raw) hraw),
      (sub (x := raw) (y := 2) hraw (by decide) (by omega)), (valid (x := (raw - 2)) (Nat.lt_of_le_of_lt (Nat.sub_le _ _) hraw)),
      rfl, (valid (x := (raw - 2)) (Nat.lt_of_le_of_lt (Nat.sub_le _ _) hraw)),
      rfl, (valid (x := h) hh),
      (cmp_lt (x := (raw - 2)) (y := h) (Nat.lt_of_le_of_lt (Nat.sub_le _ _) hraw) hh (by simp <;> omega)), rfl,
      rfl, (valid (x := h) hh),
      (cmp_ge (x := h) (y := 2) hh (by decide) (by simp <;> omega)), rfl,
      rfl, (valid (x := h) hh),
      (sub (x := h) (y := 2) hh (by decide) (by omega)), (valid (x := (h - 2)) (Nat.lt_of_le_of_lt (Nat.sub_le _ _) hh)), rfl, rfl⟩

theorem reflect101_composed_5 (raw h : Nat) (hraw : raw < limit) (hh : h < limit)
    (_e0 : ¬ (raw < 2))
    (_e1 : ¬ ((raw - 2) < h))
    (_e2 : ¬ (h ≥ 2)) :
    Returns prog 9 [word raw, word h] (word 0) := by
  refine start Captured.body_9
    [word raw, .bool false, word raw, word (raw - 2), word (raw - 2), word h, .bool false, word h, .bool false, word 0] rfl rfl ?_ ?_
  · change (checkVal (word raw) (.int .isize false) && (checkVal (word h) (.int .isize false) && true)) = true
    rw [valid hraw, valid hh]; rfl
  · exact ⟨rfl, (valid (x := raw) hraw),
      (cmp_lt (x := raw) (y := 2) hraw (by decide) (by simp <;> omega)), rfl,
      rfl, (valid (x := raw) hraw),
      (sub (x := raw) (y := 2) hraw (by decide) (by omega)), (valid (x := (raw - 2)) (Nat.lt_of_le_of_lt (Nat.sub_le _ _) hraw)),
      rfl, (valid (x := (raw - 2)) (Nat.lt_of_le_of_lt (Nat.sub_le _ _) hraw)),
      rfl, (valid (x := h) hh),
      (cmp_lt (x := (raw - 2)) (y := h) (Nat.lt_of_le_of_lt (Nat.sub_le _ _) hraw) hh (by simp <;> omega)), rfl,
      rfl, (valid (x := h) hh),
      (cmp_ge (x := h) (y := 2) hh (by decide) (by simp <;> omega)), rfl,
      rfl, rfl, rfl, rfl⟩

theorem reflect101_composed (raw h : Nat) (hraw : raw < limit) (hh : h < limit) :
    Returns prog 9 [word raw, word h] (if raw < 2 then (if (2 - raw) < h then (word (2 - raw)) else (if h ≥ 2 then (word (h - 2)) else (word 0))) else (if (raw - 2) < h then (word (raw - 2)) else (if h ≥ 2 then (word (h - 2)) else (word 0)))) := by
  repeat' first
    | split
    | exact reflect101_composed_0 raw h hraw hh (by assumption) (by assumption)
    | exact reflect101_composed_1 raw h hraw hh (by assumption) (by assumption) (by assumption)
    | exact reflect101_composed_2 raw h hraw hh (by assumption) (by assumption) (by assumption)
    | exact reflect101_composed_3 raw h hraw hh (by assumption) (by assumption)
    | exact reflect101_composed_4 raw h hraw hh (by assumption) (by assumption) (by assumption)
    | exact reflect101_composed_5 raw h hraw hh (by assumption) (by assumption) (by assumption)

theorem reflect101_high_0 (x h : Nat) (hx : x < limit) (hh : h < limit)
    (_e0 : x < h) :
    Returns prog 10 [word x, word h] (word x) := by
  refine start Captured.body_10
    [word x, word h, .bool true, word x] rfl rfl ?_ ?_
  · change (checkVal (word x) (.int .isize false) && (checkVal (word h) (.int .isize false) && true)) = true
    rw [valid hx, valid hh]; rfl
  · exact ⟨rfl, (valid (x := x) hx),
      rfl, (valid (x := h) hh),
      (cmp_lt (x := x) (y := h) hx hh (by simp <;> omega)), rfl,
      rfl, (valid (x := x) hx), rfl, rfl⟩

theorem reflect101_high_1 (x h : Nat) (hx : x < limit) (hh : h < limit)
    (_e0 : ¬ (x < h))
    (_e1 : h ≥ 2)
    (_e2 : (x - h) ≤ (h - 2)) :
    Returns prog 10 [word x, word h] (word ((h - 2) - (x - h))) := by
  refine start Captured.body_10
    [word x, word h, .bool false, word h, .bool true, word x, word h, word (x - h), word h, word (h - 2), .bool true, word h, word (h - 2), word x, word h, word (x - h), word ((h - 2) - (x - h))] rfl rfl ?_ ?_
  · change (checkVal (word x) (.int .isize false) && (checkVal (word h) (.int .isize false) && true)) = true
    rw [valid hx, valid hh]; rfl
  · exact ⟨rfl, (valid (x := x) hx),
      rfl, (valid (x := h) hh),
      (cmp_lt (x := x) (y := h) hx hh (by simp <;> omega)), rfl,
      rfl, (valid (x := h) hh),
      (cmp_ge (x := h) (y := 2) hh (by decide) (by simp <;> omega)), rfl,
      rfl, (valid (x := x) hx),
      rfl, (valid (x := h) hh),
      (sub (x := x) (y := h) hx hh (by omega)), (valid (x := (x - h)) (Nat.lt_of_le_of_lt (Nat.sub_le _ _) hx)),
      rfl, (valid (x := h) hh),
      (sub (x := h) (y := 2) hh (by decide) (by omega)), (valid (x := (h - 2)) (Nat.lt_of_le_of_lt (Nat.sub_le _ _) hh)),
      (cmp_le (x := (x - h)) (y := (h - 2)) (Nat.lt_of_le_of_lt (Nat.sub_le _ _) hx) (Nat.lt_of_le_of_lt (Nat.sub_le _ _) hh) (by simp <;> omega)), rfl,
      rfl, (valid (x := h) hh),
      (sub (x := h) (y := 2) hh (by decide) (by omega)), (valid (x := (h - 2)) (Nat.lt_of_le_of_lt (Nat.sub_le _ _) hh)),
      rfl, (valid (x := x) hx),
      rfl, (valid (x := h) hh),
      (sub (x := x) (y := h) hx hh (by omega)), (valid (x := (x - h)) (Nat.lt_of_le_of_lt (Nat.sub_le _ _) hx)),
      (sub (x := (h - 2)) (y := (x - h)) (Nat.lt_of_le_of_lt (Nat.sub_le _ _) hh) (Nat.lt_of_le_of_lt (Nat.sub_le _ _) hx) (by omega)), (valid (x := ((h - 2) - (x - h))) (Nat.lt_of_le_of_lt (Nat.sub_le _ _) (Nat.lt_of_le_of_lt (Nat.sub_le _ _) hh))), rfl, rfl⟩

theorem reflect101_high_2 (x h : Nat) (hx : x < limit) (hh : h < limit)
    (_e0 : ¬ (x < h))
    (_e1 : h ≥ 2)
    (_e2 : ¬ ((x - h) ≤ (h - 2))) :
    Returns prog 10 [word x, word h] (word 0) := by
  refine start Captured.body_10
    [word x, word h, .bool false, word h, .bool true, word x, word h, word (x - h), word h, word (h - 2), .bool false, word 0] rfl rfl ?_ ?_
  · change (checkVal (word x) (.int .isize false) && (checkVal (word h) (.int .isize false) && true)) = true
    rw [valid hx, valid hh]; rfl
  · exact ⟨rfl, (valid (x := x) hx),
      rfl, (valid (x := h) hh),
      (cmp_lt (x := x) (y := h) hx hh (by simp <;> omega)), rfl,
      rfl, (valid (x := h) hh),
      (cmp_ge (x := h) (y := 2) hh (by decide) (by simp <;> omega)), rfl,
      rfl, (valid (x := x) hx),
      rfl, (valid (x := h) hh),
      (sub (x := x) (y := h) hx hh (by omega)), (valid (x := (x - h)) (Nat.lt_of_le_of_lt (Nat.sub_le _ _) hx)),
      rfl, (valid (x := h) hh),
      (sub (x := h) (y := 2) hh (by decide) (by omega)), (valid (x := (h - 2)) (Nat.lt_of_le_of_lt (Nat.sub_le _ _) hh)),
      (cmp_le (x := (x - h)) (y := (h - 2)) (Nat.lt_of_le_of_lt (Nat.sub_le _ _) hx) (Nat.lt_of_le_of_lt (Nat.sub_le _ _) hh) (by simp <;> omega)), rfl,
      rfl, rfl, rfl, rfl⟩

theorem reflect101_high_3 (x h : Nat) (hx : x < limit) (hh : h < limit)
    (_e0 : ¬ (x < h))
    (_e1 : ¬ (h ≥ 2)) :
    Returns prog 10 [word x, word h] (word 0) := by
  refine start Captured.body_10
    [word x, word h, .bool false, word h, .bool false, word 0] rfl rfl ?_ ?_
  · change (checkVal (word x) (.int .isize false) && (checkVal (word h) (.int .isize false) && true)) = true
    rw [valid hx, valid hh]; rfl
  · exact ⟨rfl, (valid (x := x) hx),
      rfl, (valid (x := h) hh),
      (cmp_lt (x := x) (y := h) hx hh (by simp <;> omega)), rfl,
      rfl, (valid (x := h) hh),
      (cmp_ge (x := h) (y := 2) hh (by decide) (by simp <;> omega)), rfl,
      rfl, rfl, rfl, rfl⟩

theorem reflect101_high (x h : Nat) (hx : x < limit) (hh : h < limit) :
    Returns prog 10 [word x, word h] (if x < h then (word x) else (if h ≥ 2 then (if (x - h) ≤ (h - 2) then (word ((h - 2) - (x - h))) else (word 0)) else (word 0))) := by
  repeat' first
    | split
    | exact reflect101_high_0 x h hx hh (by assumption)
    | exact reflect101_high_1 x h hx hh (by assumption) (by assumption) (by assumption)
    | exact reflect101_high_2 x h hx hh (by assumption) (by assumption) (by assumption)
    | exact reflect101_high_3 x h hx hh (by assumption) (by assumption)

theorem reflect101_low_0 (x k : Nat) (hx : x < limit) (hk : k < limit)
    (_e0 : x ≥ k) :
    Returns prog 11 [word x, word k] (word (x - k)) := by
  refine start Captured.body_11
    [word x, word k, .bool true, word x, word k, word (x - k)] rfl rfl ?_ ?_
  · change (checkVal (word x) (.int .isize false) && (checkVal (word k) (.int .isize false) && true)) = true
    rw [valid hx, valid hk]; rfl
  · exact ⟨rfl, (valid (x := x) hx),
      rfl, (valid (x := k) hk),
      (cmp_ge (x := x) (y := k) hx hk (by simp <;> omega)), rfl,
      rfl, (valid (x := x) hx),
      rfl, (valid (x := k) hk),
      (sub (x := x) (y := k) hx hk (by omega)), (valid (x := (x - k)) (Nat.lt_of_le_of_lt (Nat.sub_le _ _) hx)), rfl, rfl⟩

theorem reflect101_low_1 (x k : Nat) (hx : x < limit) (hk : k < limit)
    (_e0 : ¬ (x ≥ k)) :
    Returns prog 11 [word x, word k] (word (k - x)) := by
  refine start Captured.body_11
    [word x, word k, .bool false, word k, word x, word (k - x)] rfl rfl ?_ ?_
  · change (checkVal (word x) (.int .isize false) && (checkVal (word k) (.int .isize false) && true)) = true
    rw [valid hx, valid hk]; rfl
  · exact ⟨rfl, (valid (x := x) hx),
      rfl, (valid (x := k) hk),
      (cmp_ge (x := x) (y := k) hx hk (by simp <;> omega)), rfl,
      rfl, (valid (x := k) hk),
      rfl, (valid (x := x) hx),
      (sub (x := k) (y := x) hk hx (by omega)), (valid (x := (k - x)) (Nat.lt_of_le_of_lt (Nat.sub_le _ _) hk)), rfl, rfl⟩

theorem reflect101_low (x k : Nat) (hx : x < limit) (hk : k < limit) :
    Returns prog 11 [word x, word k] (if x ≥ k then (word (x - k)) else (word (k - x))) := by
  repeat' first
    | split
    | exact reflect101_low_0 x k hx hk (by assumption)
    | exact reflect101_low_1 x k hx hk (by assumption)

theorem ring_next_index_0 (i c : Nat) (hi : i < limit) (hc : c < limit)
    (_e0 : c > 0)
    (_e1 : i < (c - 1)) :
    Returns prog 12 [word i, word c] (word ((i + 1) % limit)) := by
  refine start Captured.body_12
    [word c, .bool true, word i, word c, word (c - 1), .bool true, word i, word ((i + 1) % limit)] rfl rfl ?_ ?_
  · change (checkVal (word i) (.int .isize false) && (checkVal (word c) (.int .isize false) && true)) = true
    rw [valid hi, valid hc]; rfl
  · exact ⟨rfl, (valid (x := c) hc),
      (cmp_gt (x := c) (y := 0) hc (by decide) (by simp <;> omega)), rfl,
      rfl, (valid (x := i) hi),
      rfl, (valid (x := c) hc),
      (sub (x := c) (y := 1) hc (by decide) (by omega)), (valid (x := (c - 1)) (Nat.lt_of_le_of_lt (Nat.sub_le _ _) hc)),
      (cmp_lt (x := i) (y := (c - 1)) hi (Nat.lt_of_le_of_lt (Nat.sub_le _ _) hc) (by simp <;> omega)), rfl,
      rfl, (valid (x := i) hi),
      (add (x := i) (y := 1) hi (by decide)), (valid (x := ((i + 1) % limit)) (Nat.mod_lt _ (by decide : 0 < limit))), rfl, rfl⟩

theorem ring_next_index_1 (i c : Nat) (hi : i < limit) (hc : c < limit)
    (_e0 : c > 0)
    (_e1 : ¬ (i < (c - 1))) :
    Returns prog 12 [word i, word c] (word 0) := by
  refine start Captured.body_12
    [word c, .bool true, word i, word c, word (c - 1), .bool false, word 0] rfl rfl ?_ ?_
  · change (checkVal (word i) (.int .isize false) && (checkVal (word c) (.int .isize false) && true)) = true
    rw [valid hi, valid hc]; rfl
  · exact ⟨rfl, (valid (x := c) hc),
      (cmp_gt (x := c) (y := 0) hc (by decide) (by simp <;> omega)), rfl,
      rfl, (valid (x := i) hi),
      rfl, (valid (x := c) hc),
      (sub (x := c) (y := 1) hc (by decide) (by omega)), (valid (x := (c - 1)) (Nat.lt_of_le_of_lt (Nat.sub_le _ _) hc)),
      (cmp_lt (x := i) (y := (c - 1)) hi (Nat.lt_of_le_of_lt (Nat.sub_le _ _) hc) (by simp <;> omega)), rfl,
      rfl, rfl, rfl, rfl⟩

theorem ring_next_index_2 (i c : Nat) (hi : i < limit) (hc : c < limit)
    (_e0 : ¬ (c > 0)) :
    Returns prog 12 [word i, word c] (word 0) := by
  refine start Captured.body_12
    [word c, .bool false, word 0] rfl rfl ?_ ?_
  · change (checkVal (word i) (.int .isize false) && (checkVal (word c) (.int .isize false) && true)) = true
    rw [valid hi, valid hc]; rfl
  · exact ⟨rfl, (valid (x := c) hc),
      (cmp_gt (x := c) (y := 0) hc (by decide) (by simp <;> omega)), rfl,
      rfl, rfl, rfl, rfl⟩

theorem ring_next_index (i c : Nat) (hi : i < limit) (hc : c < limit) :
    Returns prog 12 [word i, word c] (if c > 0 then (if i < (c - 1) then (word ((i + 1) % limit)) else (word 0)) else (word 0)) := by
  repeat' first
    | split
    | exact ring_next_index_0 i c hi hc (by assumption) (by assumption)
    | exact ring_next_index_1 i c hi hc (by assumption) (by assumption)
    | exact ring_next_index_2 i c hi hc (by assumption)


-- Invert the actual Profile v1 entry check. In particular the upper 64
-- bits must be clear. No functional preconditions are used here.
theorem peel {args ts}
    (h : checkArgsMatch args (.int .isize false :: ts) = true) :
    ∃ n tail, args = word n :: tail ∧ n < limit ∧ checkArgsMatch tail ts = true := by
  obtain ⟨v,t,rfl,hv,ht⟩ := checkArgsMatch_cons_iff.mp h
  obtain ⟨b,rfl,hb⟩ := checkVal_int_iff.mp hv
  have lo : b.toNat < limit := by
    rw [← hb, toNat_truncateBits]
    exact Nat.mod_lt _ (by decide : 0 < limit)
  refine ⟨b.toNat,t,?_,lo,ht⟩
  have eq : BitVec.ofNat 128 b.toNat = b := bitVec_eq_of_toNat_eq (bits lo)
  unfold word
  rw [eq]

theorem safe1 {i : Nat} {body : Body} {pre : List Val → Prop}
    (found : Trusted.MirSemantics.getElem? prog.bodies i = some body)
    (adm : BodyStaticAdmitted prog body = true)
    (types : (body.locals.drop 1).take body.argumentCount = [.int .isize false])
    (total : ∀ a : Nat, a < limit → 
      ∃ v, Returns prog i [word a] v) :
    BodyVerified prog i body pre := by
  refine ⟨found, adm, ?_⟩
  intro args h _
  unfold ValidEntryArgs at h
  rw [types] at h
  obtain ⟨a,_,rfl,ha,h⟩ := peel h
  rw [checkArgsMatch_nil_iff.mp h]
  obtain ⟨v,hv⟩ := total a ha
  exact hv.1.1

theorem safe2 {i : Nat} {body : Body} {pre : List Val → Prop}
    (found : Trusted.MirSemantics.getElem? prog.bodies i = some body)
    (adm : BodyStaticAdmitted prog body = true)
    (types : (body.locals.drop 1).take body.argumentCount = [.int .isize false, .int .isize false])
    (total : ∀ a b : Nat, a < limit → b < limit → 
      ∃ v, Returns prog i [word a, word b] v) :
    BodyVerified prog i body pre := by
  refine ⟨found, adm, ?_⟩
  intro args h _
  unfold ValidEntryArgs at h
  rw [types] at h
  obtain ⟨a,_,rfl,ha,h⟩ := peel h
  obtain ⟨b,_,rfl,hb,h⟩ := peel h
  rw [checkArgsMatch_nil_iff.mp h]
  obtain ⟨v,hv⟩ := total a b ha hb
  exact hv.1.1

theorem safe3 {i : Nat} {body : Body} {pre : List Val → Prop}
    (found : Trusted.MirSemantics.getElem? prog.bodies i = some body)
    (adm : BodyStaticAdmitted prog body = true)
    (types : (body.locals.drop 1).take body.argumentCount = [.int .isize false, .int .isize false, .int .isize false])
    (total : ∀ a b c : Nat, a < limit → b < limit → c < limit → 
      ∃ v, Returns prog i [word a, word b, word c] v) :
    BodyVerified prog i body pre := by
  refine ⟨found, adm, ?_⟩
  intro args h _
  unfold ValidEntryArgs at h
  rw [types] at h
  obtain ⟨a,_,rfl,ha,h⟩ := peel h
  obtain ⟨b,_,rfl,hb,h⟩ := peel h
  obtain ⟨c,_,rfl,hc,h⟩ := peel h
  rw [checkArgsMatch_nil_iff.mp h]
  obtain ⟨v,hv⟩ := total a b c ha hb hc
  exact hv.1.1

theorem safe4 {i : Nat} {body : Body} {pre : List Val → Prop}
    (found : Trusted.MirSemantics.getElem? prog.bodies i = some body)
    (adm : BodyStaticAdmitted prog body = true)
    (types : (body.locals.drop 1).take body.argumentCount = [.int .isize false, .int .isize false, .int .isize false, .int .isize false])
    (total : ∀ a b c d : Nat, a < limit → b < limit → c < limit → d < limit → 
      ∃ v, Returns prog i [word a, word b, word c, word d] v) :
    BodyVerified prog i body pre := by
  refine ⟨found, adm, ?_⟩
  intro args h _
  unfold ValidEntryArgs at h
  rw [types] at h
  obtain ⟨a,_,rfl,ha,h⟩ := peel h
  obtain ⟨b,_,rfl,hb,h⟩ := peel h
  obtain ⟨c,_,rfl,hc,h⟩ := peel h
  obtain ⟨d,_,rfl,hd,h⟩ := peel h
  rw [checkArgsMatch_nil_iff.mp h]
  obtain ⟨v,hv⟩ := total a b c d ha hb hc hd
  exact hv.1.1

theorem allSafe (i : Nat) (body : Body)
    (found : Trusted.MirSemantics.getElem? prog.bodies i = some body) :
    BodyVerified prog i body (specs.safety body.identity) := by
  rcases i with _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | i
  · have eq : Captured.body_0 = body := Option.some.inj found
    subst body
    exact safe2 found rfl rfl fun a b ha hb =>
      ⟨_, cell_grid_cells _ _ ha hb⟩
  · have eq : Captured.body_1 = body := Option.some.inj found
    subst body
    exact safe2 found rfl rfl fun a b ha hb =>
      ⟨_, cell_grid_x_start _ _ ha hb⟩
  · have eq : Captured.body_2 = body := Option.some.inj found
    subst body
    exact safe4 found rfl rfl fun a b c d ha hb hc hd =>
      ⟨_, cell_pixel_in_bounds _ _ _ _ ha hb hc hd⟩
  · have eq : Captured.body_3 = body := Option.some.inj found
    subst body
    exact safe1 found rfl rfl fun a ha =>
      ⟨_, fast_cell_score_buf_rows _ ha⟩
  · have eq : Captured.body_4 = body := Option.some.inj found
    subst body
    exact safe3 found rfl rfl fun a b c ha hb hc =>
      ⟨_, fast_cell_score_slot _ _ _ ha hb hc⟩
  · have eq : Captured.body_5 = body := Option.some.inj found
    subst body
    exact safe1 found rfl rfl fun a ha =>
      ⟨_, fast_cell_strip_rows _ ha⟩
  · have eq : Captured.body_6 = body := Option.some.inj found
    subst body
    exact safe2 found rfl rfl fun a b ha hb =>
      ⟨_, onewait_budget_safe _ _ ha hb⟩
  · have eq : Captured.body_7 = body := Option.some.inj found
    subst body
    exact safe3 found rfl rfl fun a b c ha hb hc =>
      ⟨_, pyramid_level_fits _ _ _ ha hb hc⟩
  · have eq : Captured.body_8 = body := Option.some.inj found
    subst body
    exact safe1 found rfl rfl fun a ha =>
      ⟨_, pyramid_next_dim _ ha⟩
  · have eq : Captured.body_9 = body := Option.some.inj found
    subst body
    exact safe2 found rfl rfl fun a b ha hb =>
      ⟨_, reflect101_composed _ _ ha hb⟩
  · have eq : Captured.body_10 = body := Option.some.inj found
    subst body
    exact safe2 found rfl rfl fun a b ha hb =>
      ⟨_, reflect101_high _ _ ha hb⟩
  · have eq : Captured.body_11 = body := Option.some.inj found
    subst body
    exact safe2 found rfl rfl fun a b ha hb =>
      ⟨_, reflect101_low _ _ ha hb⟩
  · have eq : Captured.body_12 = body := Option.some.inj found
    subst body
    exact safe2 found rfl rfl fun a b ha hb =>
      ⟨_, ring_next_index _ _ ha hb⟩
  · cases found


-- Client arithmetic, independent of the execution traces.
theorem linear {y rows x w : Nat} (hy : y < rows) (hx : x < w) :
    y * w + x < rows * w := by
  have h := Nat.mul_le_mul_right w hy
  rw [Nat.succ_mul] at h
  omega

theorem packed {s size : Nat} (h : s < size) : Packed s size := by
  have hmax := Nat.le_max_right 128 ((size + 3) / 4)
  exact ⟨h, by omega⟩

theorem strips {c step rows : Nat} (hc : 8 ≤ c)
    (small : c ≤ 48 → step = c-6 ∧ rows = step)
    (large : 48 < c → c-6 ≤ 2*step ∧ 2*step ≤ c-5 ∧ rows = step+1) :
    Strips c step rows := by
  have s : 0 < step ∧ step ≤ c-6 ∧ c-6 ≤ 2*step := by
    by_cases h : c ≤ 48
    · have := small h; omega
    · have := large (by omega); omega
  refine ⟨s.1, s.2.1, ?_⟩
  intro i hi
  have bound := (Nat.le_div_iff_mul_le s.1).mp hi
  rw [Nat.succ_mul] at bound
  have two : i < 2 := by
    by_cases h : 2 ≤ i
    · have := Nat.mul_le_mul_right step h; omega
    · omega
  have pos : i*step = 0 ∨ i*step = step := by
    cases i with
    | zero => exact Or.inl (Nat.zero_mul _)
    | succ i =>
      have z : i = 0 := by omega
      subst i; exact Or.inr (Nat.one_mul _)
  have lo : (if i*step = 0 then 0 else i*step-1) = i*step-1 := by split <;> omega
  dsimp (config := {zetaHave := true}) only
  rw [lo]
  have span : min (min (i*step+step) (c-6)+1) (c-6) - (i*step-1) ≤ rows := by
    by_cases h : c ≤ 48
    · have := small h; omega
    · have := large (by omega); omega
  refine ⟨by omega, by omega, by omega, span, ?_⟩
  intro halo hh
  constructor
  · intro x y dx dy hx hy hy' dx' dy' nx nx' ny ny'
    refine ⟨by omega, by omega, by omega, ?_⟩
    intro col h1 h2
    apply packed
    apply linear <;> omega
  · intro x y dx dy hx hy dx' dy'
    rw [Nat.add_assoc]
    apply packed
    apply linear <;> omega

theorem lastSource {w h l : Nat} (hl : 0 < l) :
    Fits w h l ↔ 3 ≤ w / 2^(l-1) ∧ 3 ≤ h / 2^(l-1) := by
  constructor
  · intro f; exact f (l-1) (by omega)
  · intro last i hi
    have power : 2^i ≤ 2^(l-1) := Nat.pow_le_pow_right (by decide) (by omega)
    have pos : 0 < 2^i := Nat.pow_pos (by decide)
    exact ⟨Nat.le_trans last.1 (Nat.div_le_div_left power pos),
      Nat.le_trans last.2 (Nat.div_le_div_left power pos)⟩

theorem contract : geometry prog := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro w c hw g
    obtain ⟨pos,le⟩ := g
    refine ⟨_, cell_grid_cells_1 w c hw (by omega) (by omega), Nat.div_pos le pos, ?_, ?_⟩
    · exact Nat.div_mul_le_self _ _
    · rw [Nat.add_mul, Nat.one_mul, Nat.div_mul_self_eq_mod_sub_self]
      have := Nat.mod_lt w pos
      omega
  · intro w c hw g
    obtain ⟨pos,le⟩ := g
    exact ⟨_, cell_grid_x_start_1 w c hw (by omega) (by omega), by omega, by omega⟩
  · intro w c col x hw g hj hx
    obtain ⟨pos,le⟩ := g
    have := Nat.div_le_self w c
    have ret := cell_pixel_in_bounds_0 w c col x hw (by omega) (by omega) (by omega) hx
    rw [decide_eq_true hj] at ret
    have off := linear hj hx
    rw [Nat.div_mul_self_eq_mod_sub_self] at off
    exact ⟨ret, by omega⟩
  · intro c lo hi
    have hc := Nat.lt_of_le_of_lt hi (by decide : 128 < limit)
    by_cases h : c ≤ 48
    · refine ⟨_, _, fast_cell_strip_rows_1 c hc (by omega) h,
        fast_cell_score_buf_rows_1 c hc (by omega) h, ?_, ?_, strips lo ?_ ?_⟩ <;> omega
    · refine ⟨_, _, fast_cell_strip_rows_2 c hc (by omega) h,
        fast_cell_score_buf_rows_2 c hc (by omega) h, ?_, ?_, strips lo ?_ ?_⟩ <;> omega
  · intro y w x rows hy hx size
    have slot := linear hy hx
    have wr := Nat.mul_le_mul_right w (show 1 ≤ rows by omega)
    have rh := Nat.mul_le_mul_left rows (show 1 ≤ w by omega)
    rw [Nat.one_mul] at wr
    rw [Nat.mul_one] at rh
    have ret := fast_cell_score_slot y w x (by omega) (by omega) (by omega)
    rw [Nat.mod_eq_of_lt (show y*w < limit by omega),
      Nat.mod_eq_of_lt (show y*w+x < limit by omega)] at ret
    exact ⟨_, ret, rfl, packed slot⟩
  · intro cap s hc hs
    have ret := onewait_budget_safe cap s hc hs
    split at ret <;> refine ⟨_, ret, by omega, by omega, by omega, ?_⟩ <;>
      intro h ⟨d,eq⟩ <;> omega
  · intro w h l hw hh hl
    have ret := pyramid_level_fits w h l hw hh hl
    by_cases zero : l = 0
    · subst l
      exact ⟨true, ret, ⟨fun _ i hi => False.elim (Nat.not_lt_zero i hi), fun _ => rfl⟩⟩
    rw [if_neg zero] at ret
    by_cases huge : l ≥ 64
    · rw [if_pos huge] at ret
      refine ⟨false, ret, ?_⟩
      have bad : ¬ Fits w h l := by
        intro f
        have tiny := (f 63 (by omega)).1
        have := (Nat.le_div_iff_mul_le (by decide : 0 < 2^63)).mp tiny
        exact Nat.not_lt_of_ge (Nat.le_trans (by decide : limit ≤ 3*2^63) this) hw
      simp [bad]
    · rw [if_neg huge] at ret
      refine ⟨_, ret, ?_⟩
      rw [lastSource (by omega)]
      simp
  · intro d hd
    exact ⟨_, pyramid_next_dim d hd, by omega, by omega, by omega⟩
  · intro raw h hr hh size stop
    have ret := reflect101_composed raw h hr hh
    unfold Mirror
    repeat' first | split at ret | exact ⟨_, ret, by omega, by omega, by omega⟩
  · intro x h hx hh size stop
    have ret := reflect101_high x h hx hh
    unfold Mirror
    repeat' first | split at ret | exact ⟨_, ret, by omega, by omega, by omega⟩
  · intro x k hx hk
    have ret := reflect101_low x k hx hk
    split at ret <;> exact ⟨_, ret, by omega⟩
  · intro i c hi hc pos
    have ret := ring_next_index i c hi hc
    rw [if_pos pos] at ret
    split at ret
    · rw [Nat.mod_eq_of_lt (show i+1 < limit by omega)] at ret
      exact ⟨_, ret, by omega, by omega, by omega⟩
    · exact ⟨_, ret, by omega, by omega, by omega⟩
  · intro cols rows px py size hx hy
    rw [Nat.mul_comm] at size
    exact Nat.lt_of_lt_of_le (linear hy hx) size

public theorem verify : Expected.claim :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl, allSafe, contract⟩

end Proof
