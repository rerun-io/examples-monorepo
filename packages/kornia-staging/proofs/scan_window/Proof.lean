module
prelude
public import Expected
import Anneal.MirWp.Reflection
import Init.RCases
import Init.Tactics
import Init.Omega
import Init.Data.Bool
import Init.Data.Nat.Lemmas
import Init.ByCases
import Init.Data.Nat.Div.Lemmas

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
    (BitVec.ofNat 128 x).toNat < intWidthModulus .i32 := by rw [bits h]; exact h

theorem valid {x : Nat} (h : x < limit) : checkVal (word x) (.int .i32 false) = true :=
  checkVal_scalar_of_toNat_lt (small h)

theorem decode {x : Nat} (h : x < limit) :
    decodeScalar ⟨.i32,false,BitVec.ofNat 128 x⟩ = Int.ofNat x := by
  rw [decodeScalar_unsigned_of_lt (small h), bits h]

theorem pack {x : Nat} (h : x < limit) :
    truncateBits .i32 (bvOfInt 128 (Int.ofNat x)) = BitVec.ofNat 128 x := by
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
    rw [ite_bool_false (b := BinOp.div.isShift) rfl, ite_bool_false (b := (!(IntWidth.i32.beq .i32 && false == false))) rfl, ite_bool_false (b := (true && Int.ofNat (y+1) == 0)) rfl, ite_bool_false (b := (false && true && _)) rfl, truncateScalar_unsigned_eq]
    dsimp only
    rw [ite_bool_false (b := (_ && BinOp.div.isUnchecked)) (Bool.and_false _)]
    change Except.ok (Val.scalar ⟨.i32,false,truncateBits .i32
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
    rw [ite_bool_false (b := BinOp.rem.isShift) rfl, ite_bool_false (b := (!(IntWidth.i32.beq .i32 && false == false))) rfl, ite_bool_false (b := (true && Int.ofNat (y+1) == 0)) rfl, ite_bool_false (b := (false && true && _)) rfl, truncateScalar_unsigned_eq]
    dsimp only
    rw [ite_bool_false (b := (_ && BinOp.rem.isUnchecked)) (Bool.and_false _)]
    change Except.ok (Val.scalar ⟨.i32,false,truncateBits .i32
      (bvOfInt 128 (Int.ofNat (x%(y+1))))⟩) = _
    rw [pack (Nat.lt_of_le_of_lt (Nat.mod_le _ _) a)]

theorem sub {x y : Nat} (a : x < limit) (b : y < limit) (h : y ≤ x) :
    evalBinOp .sub (word x) (word y) = .ok (word (x-y)) := by
  rw [word, word, evalBinOp_sub_unsigned_eq _ (small a) (small b), bits a, bits b]
  have eq : Nat.mod (x + (intWidthModulus .i32 - y)) (intWidthModulus .i32) = x-y := by
    change (x + (limit - y)) % limit = x-y
    rw [show x + (limit-y) = x-y+limit by omega, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
  rw [eq]; rfl

theorem add {x y : Nat} (a : x < limit) (b : y < limit) :
    evalBinOp .add (word x) (word y) = .ok (word ((x + y) % limit)) := by
  rw [word, word, evalBinOp_add_unsigned_eq _ (small a) (small b), bits a, bits b]; rfl

theorem mul {x y : Nat} (a : x < limit) (b : y < limit) :
    evalBinOp .mul (word x) (word y) = .ok (word ((x * y) % limit)) := by
  rw [word, word, evalBinOp_mul_unsigned_eq _ (small a) (small b), bits a, bits b]; rfl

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

theorem scan_chunk_size (a : Nat) (ha : a < limit) :
    Returns prog 0 [word a] (word (((a + 63) % limit) / 64)) := by
  refine start Captured.body_0
    [word a, word ((a + 63) % limit), .bool false, word (((a + 63) % limit) / 64)] rfl rfl ?_ ?_
  · change (checkVal (word a) (.int .i32 false) && true) = true
    rw [valid ha]; rfl
  · exact ⟨rfl, valid (x := a) ha,
      add (x := a) (y := 63) ha (by decide), valid (x := ((a + 63) % limit)) (Nat.mod_lt _ (by decide : 0 < limit)),
      eqZero (x := 64) (by decide) (by simp <;> omega), rfl,
      divide (x := ((a + 63) % limit)) (y := 64) (Nat.mod_lt _ (by decide : 0 < limit)) (by decide) (by omega), valid (x := (((a + 63) % limit) / 64)) (Nat.lt_of_le_of_lt (Nat.div_le_self _ _) (Nat.mod_lt _ (by decide : 0 < limit))), rfl, rfl⟩

theorem scan_range_start (a b : Nat) (ha : a < limit) (hb : b < limit) :
    Returns prog 1 [word a, word b] (word ((a * b) % limit)) := by
  refine start Captured.body_1
    [word a, word b, word ((a * b) % limit)] rfl rfl ?_ ?_
  · change (checkVal (word a) (.int .i32 false) && (checkVal (word b) (.int .i32 false) && true)) = true
    rw [valid ha, valid hb]; rfl
  · exact ⟨rfl, valid (x := a) ha,
      rfl, valid (x := b) hb,
      mul (x := a) (y := b) ha hb, valid (x := ((a * b) % limit)) (Nat.mod_lt _ (by decide : 0 < limit)), rfl, rfl⟩

theorem scan_range_end_yes (a b c : Nat) (ha : a < limit) (hb : b < limit) (hc : c < limit)
    (branch : ((a + b) % limit < c)) :
    Returns prog 2 [word a, word b, word c] (word ((a + b) % limit)) := by
  refine start Captured.body_2
    [word a, word b, word ((a + b) % limit), word ((a + b) % limit), word c, .bool true, word ((a + b) % limit)] rfl rfl ?_ ?_
  · change (checkVal (word a) (.int .i32 false) && (checkVal (word b) (.int .i32 false) && (checkVal (word c) (.int .i32 false) && true))) = true
    rw [valid ha, valid hb, valid hc]; rfl
  · exact ⟨rfl, valid (x := a) ha,
      rfl, valid (x := b) hb,
      add (x := a) (y := b) ha hb, valid (x := ((a + b) % limit)) (Nat.mod_lt _ (by decide : 0 < limit)),
      rfl, valid (x := ((a + b) % limit)) (Nat.mod_lt _ (by decide : 0 < limit)),
      rfl, valid (x := c) hc,
      cmp_lt (x := ((a + b) % limit)) (y := c) (Nat.mod_lt _ (by decide : 0 < limit)) hc (by simp <;> omega), rfl,
      rfl, valid (x := ((a + b) % limit)) (Nat.mod_lt _ (by decide : 0 < limit)), rfl, rfl⟩

theorem scan_range_end_no (a b c : Nat) (ha : a < limit) (hb : b < limit) (hc : c < limit)
    (branch : ¬ ((a + b) % limit < c)) :
    Returns prog 2 [word a, word b, word c] (word c) := by
  refine start Captured.body_2
    [word a, word b, word ((a + b) % limit), word ((a + b) % limit), word c, .bool false, word c] rfl rfl ?_ ?_
  · change (checkVal (word a) (.int .i32 false) && (checkVal (word b) (.int .i32 false) && (checkVal (word c) (.int .i32 false) && true))) = true
    rw [valid ha, valid hb, valid hc]; rfl
  · exact ⟨rfl, valid (x := a) ha,
      rfl, valid (x := b) hb,
      add (x := a) (y := b) ha hb, valid (x := ((a + b) % limit)) (Nat.mod_lt _ (by decide : 0 < limit)),
      rfl, valid (x := ((a + b) % limit)) (Nat.mod_lt _ (by decide : 0 < limit)),
      rfl, valid (x := c) hc,
      cmp_lt (x := ((a + b) % limit)) (y := c) (Nat.mod_lt _ (by decide : 0 < limit)) hc (by simp <;> omega), rfl,
      rfl, valid (x := c) hc, rfl, rfl⟩

theorem scan_range_end (a b c : Nat) (ha : a < limit) (hb : b < limit) (hc : c < limit) :
    Returns prog 2 [word a, word b, word c] (word (if (a + b) % limit < c then ((a + b) % limit) else c)) := by
  split
  · exact scan_range_end_yes a b c ha hb hc (by assumption)
  · exact scan_range_end_no a b c ha hb hc (by assumption)

theorem col_major_to_row_major_yes (a b c : Nat) (ha : a < limit) (hb : b < limit) (hc : c < limit)
    (branch : (b = 0)) :
    Returns prog 3 [word a, word b, word c] (word 0) := by
  refine start Captured.body_3
    [word b, .bool true, word 0] rfl rfl ?_ ?_
  · change (checkVal (word a) (.int .i32 false) && (checkVal (word b) (.int .i32 false) && (checkVal (word c) (.int .i32 false) && true))) = true
    rw [valid ha, valid hb, valid hc]; rfl
  · exact ⟨rfl, valid (x := b) hb,
      eqZero (x := b) hb (by simp <;> omega), rfl,
      rfl, rfl, rfl, rfl⟩

theorem col_major_to_row_major_no (a b c : Nat) (ha : a < limit) (hb : b < limit) (hc : c < limit)
    (branch : ¬ (b = 0)) :
    Returns prog 3 [word a, word b, word c] (word (((((a % b) * c) % limit) + (a / b)) % limit)) := by
  let t0 := (a % b)
  have ht0 : t0 < limit := (Nat.lt_of_le_of_lt (Nat.mod_le _ _) ha)
  let t1 := ((t0 * c) % limit)
  have ht1 : t1 < limit := (Nat.mod_lt _ (by decide : 0 < limit))
  let t2 := (a / b)
  have ht2 : t2 < limit := (Nat.lt_of_le_of_lt (Nat.div_le_self _ _) ha)
  refine start Captured.body_3
    [word b, .bool false, word a, word b, .bool false, word t0, word c, word t1, word a, word b, .bool false, word t2, word ((t1 + t2) % limit)] rfl rfl ?_ ?_
  · change (checkVal (word a) (.int .i32 false) && (checkVal (word b) (.int .i32 false) && (checkVal (word c) (.int .i32 false) && true))) = true
    rw [valid ha, valid hb, valid hc]; rfl
  · exact ⟨rfl, valid (x := b) hb,
      eqZero (x := b) hb (by simp <;> omega), rfl,
      rfl, valid (x := a) ha,
      rfl, valid (x := b) hb,
      eqZero (x := b) hb (by simp <;> omega), rfl,
      remainder (x := a) (y := b) ha hb (by omega), valid (x := t0) ht0,
      rfl, valid (x := c) hc,
      mul (x := t0) (y := c) ht0 hc, valid (x := t1) ht1,
      rfl, valid (x := a) ha,
      rfl, valid (x := b) hb,
      eqZero (x := b) hb (by simp <;> omega), rfl,
      divide (x := a) (y := b) ha hb (by omega), valid (x := t2) ht2,
      add (x := t1) (y := t2) ht1 ht2, valid (x := ((t1 + t2) % limit)) (Nat.mod_lt _ (by decide : 0 < limit)), rfl, rfl⟩

theorem col_major_to_row_major (a b c : Nat) (ha : a < limit) (hb : b < limit) (hc : c < limit) :
    Returns prog 3 [word a, word b, word c] (word (if b = 0 then 0 else (((((a % b) * c) % limit) + (a / b)) % limit))) := by
  split
  · exact col_major_to_row_major_yes a b c ha hb hc (by assumption)
  · exact col_major_to_row_major_no a b c ha hb hc (by assumption)

theorem ping_pong_src (a b : Nat) (ha : a < limit) (hb : b < limit) :
    Returns prog 4 [word a, word b] (word (((((a % 2) * 64) % limit) + b) % limit)) := by
  let t0 := (a % 2)
  have ht0 : t0 < limit := (Nat.lt_of_le_of_lt (Nat.mod_le _ _) ha)
  let t1 := ((t0 * 64) % limit)
  have ht1 : t1 < limit := (Nat.mod_lt _ (by decide : 0 < limit))
  refine start Captured.body_4
    [word a, .bool false, word t0, word t1, word b, word ((t1 + b) % limit)] rfl rfl ?_ ?_
  · change (checkVal (word a) (.int .i32 false) && (checkVal (word b) (.int .i32 false) && true)) = true
    rw [valid ha, valid hb]; rfl
  · exact ⟨rfl, valid (x := a) ha,
      eqZero (x := 2) (by decide) (by simp <;> omega), rfl,
      remainder (x := a) (y := 2) ha (by decide) (by omega), valid (x := t0) ht0,
      mul (x := t0) (y := 64) ht0 (by decide), valid (x := t1) ht1,
      rfl, valid (x := b) hb,
      add (x := t1) (y := b) ht1 hb, valid (x := ((t1 + b) % limit)) (Nat.mod_lt _ (by decide : 0 < limit)), rfl, rfl⟩

theorem ping_pong_dst (a b : Nat) (ha : a < limit) (hb : b < limit) :
    Returns prog 5 [word a, word b] (word (((((1 - (a % 2)) * 64) % limit) + b) % limit)) := by
  let t0 := (a % 2)
  have ht0 : t0 < limit := (Nat.lt_of_le_of_lt (Nat.mod_le _ _) ha)
  let t1 := (1 - t0)
  have ht1 : t1 < limit := (Nat.lt_of_le_of_lt (Nat.sub_le _ _) (by decide))
  let t2 := ((t1 * 64) % limit)
  have ht2 : t2 < limit := (Nat.mod_lt _ (by decide : 0 < limit))
  refine start Captured.body_5
    [word a, .bool false, word t0, word t1, word t2, word b, word ((t2 + b) % limit)] rfl rfl ?_ ?_
  · change (checkVal (word a) (.int .i32 false) && (checkVal (word b) (.int .i32 false) && true)) = true
    rw [valid ha, valid hb]; rfl
  · exact ⟨rfl, valid (x := a) ha,
      eqZero (x := 2) (by decide) (by simp <;> omega), rfl,
      remainder (x := a) (y := 2) ha (by decide) (by omega), valid (x := t0) ht0,
      sub (x := 1) (y := t0) (by decide) ht0 (by omega), valid (x := t1) ht1,
      mul (x := t1) (y := 64) ht1 (by decide), valid (x := t2) ht2,
      rfl, valid (x := b) hb,
      add (x := t2) (y := b) ht2 hb, valid (x := ((t2 + b) % limit)) (Nat.mod_lt _ (by decide : 0 < limit)), rfl, rfl⟩

theorem selected_xy_slots_in_bounds (a b c : Nat) (ha : a < limit) (hb : b < limit) (hc : c < limit) :
    Returns prog 6 [word a, word b, word c] (word ((1 + ((a * 2) % limit)) % limit)) := by
  refine start Captured.body_6
    [word a, word ((a * 2) % limit), word ((1 + ((a * 2) % limit)) % limit)] rfl rfl ?_ ?_
  · change (checkVal (word a) (.int .i32 false) && (checkVal (word b) (.int .i32 false) && (checkVal (word c) (.int .i32 false) && true))) = true
    rw [valid ha, valid hb, valid hc]; rfl
  · exact ⟨rfl, valid (x := a) ha,
      mul (x := a) (y := 2) ha (by decide), valid (x := ((a * 2) % limit)) (Nat.mod_lt _ (by decide : 0 < limit)),
      add (x := 1) (y := ((a * 2) % limit)) (by decide) (Nat.mod_lt _ (by decide : 0 < limit)), valid (x := ((1 + ((a * 2) % limit)) % limit)) (Nat.mod_lt _ (by decide : 0 < limit)), rfl, rfl⟩

theorem neon_pyr_next_load_end (a : Nat) (ha : a < limit) :
    Returns prog 7 [word a] (word ((((2 * a) % limit) + 14) % limit)) := by
  refine start Captured.body_7
    [word a, word ((2 * a) % limit), word ((((2 * a) % limit) + 14) % limit)] rfl rfl ?_ ?_
  · change (checkVal (word a) (.int .i32 false) && true) = true
    rw [valid ha]; rfl
  · exact ⟨rfl, valid (x := a) ha,
      mul (x := 2) (y := a) (by decide) ha, valid (x := ((2 * a) % limit)) (Nat.mod_lt _ (by decide : 0 < limit)),
      add (x := ((2 * a) % limit)) (y := 14) (Nat.mod_lt _ (by decide : 0 < limit)) (by decide), valid (x := ((((2 * a) % limit) + 14) % limit)) (Nat.mod_lt _ (by decide : 0 < limit)), rfl, rfl⟩

theorem neon_pyr_out_end (a : Nat) (ha : a < limit) :
    Returns prog 8 [word a] (word ((a + 4) % limit)) := by
  refine start Captured.body_8
    [word a, word ((a + 4) % limit)] rfl rfl ?_ ?_
  · change (checkVal (word a) (.int .i32 false) && true) = true
    rw [valid ha]; rfl
  · exact ⟨rfl, valid (x := a) ha,
      add (x := a) (y := 4) ha (by decide), valid (x := ((a + 4) % limit)) (Nat.mod_lt _ (by decide : 0 < limit)), rfl, rfl⟩

theorem window_block_end (a b : Nat) (ha : a < limit) (hb : b < limit) :
    Returns prog 9 [word a, word b] (word ((a + b) % limit)) := by
  refine start Captured.body_9
    [word a, word b, word ((a + b) % limit)] rfl rfl ?_ ?_
  · change (checkVal (word a) (.int .i32 false) && (checkVal (word b) (.int .i32 false) && true)) = true
    rw [valid ha, valid hb]; rfl
  · exact ⟨rfl, valid (x := a) ha,
      rfl, valid (x := b) hb,
      add (x := a) (y := b) ha hb, valid (x := ((a + b) % limit)) (Nat.mod_lt _ (by decide : 0 < limit)), rfl, rfl⟩

theorem marg_split_conservation (a b c d e : Nat) (ha : a < limit) (hb : b < limit) (hc : c < limit) (hd : d < limit) (he : e < limit) :
    Returns prog 10 [word a, word b, word c, word d, word e] (word ((((((((((6 * ((a + d) % limit)) % limit) + ((15 * c) % limit)) % limit) + ((6 * b) % limit)) % limit) + ((9 * d) % limit)) % limit) + ((15 * e) % limit)) % limit)) := by
  let t0 := ((a + d) % limit)
  have ht0 : t0 < limit := (Nat.mod_lt _ (by decide : 0 < limit))
  let t1 := ((6 * t0) % limit)
  have ht1 : t1 < limit := (Nat.mod_lt _ (by decide : 0 < limit))
  let t2 := ((15 * c) % limit)
  have ht2 : t2 < limit := (Nat.mod_lt _ (by decide : 0 < limit))
  let t3 := ((t1 + t2) % limit)
  have ht3 : t3 < limit := (Nat.mod_lt _ (by decide : 0 < limit))
  let t4 := ((6 * b) % limit)
  have ht4 : t4 < limit := (Nat.mod_lt _ (by decide : 0 < limit))
  let t5 := ((t3 + t4) % limit)
  have ht5 : t5 < limit := (Nat.mod_lt _ (by decide : 0 < limit))
  let t6 := ((9 * d) % limit)
  have ht6 : t6 < limit := (Nat.mod_lt _ (by decide : 0 < limit))
  let t7 := ((t5 + t6) % limit)
  have ht7 : t7 < limit := (Nat.mod_lt _ (by decide : 0 < limit))
  let t8 := ((15 * e) % limit)
  have ht8 : t8 < limit := (Nat.mod_lt _ (by decide : 0 < limit))
  refine start Captured.body_10
    [word a, word d, word t0, word t1, word c, word t2, word t3, word b, word t4, word t5, word d, word t6, word t7, word e, word t8, word ((t7 + t8) % limit)] rfl rfl ?_ ?_
  · change (checkVal (word a) (.int .i32 false) && (checkVal (word b) (.int .i32 false) && (checkVal (word c) (.int .i32 false) && (checkVal (word d) (.int .i32 false) && (checkVal (word e) (.int .i32 false) && true))))) = true
    rw [valid ha, valid hb, valid hc, valid hd, valid he]; rfl
  · exact ⟨rfl, valid (x := a) ha,
      rfl, valid (x := d) hd,
      add (x := a) (y := d) ha hd, valid (x := t0) ht0,
      mul (x := 6) (y := t0) (by decide) ht0, valid (x := t1) ht1,
      rfl, valid (x := c) hc,
      mul (x := 15) (y := c) (by decide) hc, valid (x := t2) ht2,
      add (x := t1) (y := t2) ht1 ht2, valid (x := t3) ht3,
      rfl, valid (x := b) hb,
      mul (x := 6) (y := b) (by decide) hb, valid (x := t4) ht4,
      add (x := t3) (y := t4) ht3 ht4, valid (x := t5) ht5,
      rfl, valid (x := d) hd,
      mul (x := 9) (y := d) (by decide) hd, valid (x := t6) ht6,
      add (x := t5) (y := t6) ht5 ht6, valid (x := t7) ht7,
      rfl, valid (x := e) he,
      mul (x := 15) (y := e) (by decide) he, valid (x := t8) ht8,
      add (x := t7) (y := t8) ht7 ht8, valid (x := ((t7 + t8) % limit)) (Nat.mod_lt _ (by decide : 0 < limit)), rfl, rfl⟩

theorem peel {args ts}
    (h : checkArgsMatch args (.int .i32 false :: ts) = true) :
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
    (types : (body.locals.drop 1).take body.argumentCount = [.int .i32 false])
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
    (types : (body.locals.drop 1).take body.argumentCount = [.int .i32 false, .int .i32 false])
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
    (types : (body.locals.drop 1).take body.argumentCount = [.int .i32 false, .int .i32 false, .int .i32 false])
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

theorem safe5 {i : Nat} {body : Body} {pre : List Val → Prop}
    (found : Trusted.MirSemantics.getElem? prog.bodies i = some body)
    (adm : BodyStaticAdmitted prog body = true)
    (types : (body.locals.drop 1).take body.argumentCount = [.int .i32 false, .int .i32 false, .int .i32 false, .int .i32 false, .int .i32 false])
    (total : ∀ a b c d e : Nat, a < limit → b < limit → c < limit → d < limit → e < limit →
      ∃ v, Returns prog i [word a, word b, word c, word d, word e] v) :
    BodyVerified prog i body pre := by
  refine ⟨found, adm, ?_⟩
  intro args h _
  unfold ValidEntryArgs at h
  rw [types] at h
  obtain ⟨a,_,rfl,ha,h⟩ := peel h
  obtain ⟨b,_,rfl,hb,h⟩ := peel h
  obtain ⟨c,_,rfl,hc,h⟩ := peel h
  obtain ⟨d,_,rfl,hd,h⟩ := peel h
  obtain ⟨e,_,rfl,he,h⟩ := peel h
  rw [checkArgsMatch_nil_iff.mp h]
  obtain ⟨v,hv⟩ := total a b c d e ha hb hc hd he
  exact hv.1.1

theorem allSafe (i : Nat) (body : Body)
    (found : Trusted.MirSemantics.getElem? prog.bodies i = some body) :
    BodyVerified prog i body (specs.safety body.identity) := by
  rcases i with _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | i
  · have eq : Captured.body_0 = body := Option.some.inj found
    subst body
    exact safe1 found rfl rfl fun a ha =>
      ⟨_, scan_chunk_size _ ha⟩
  · have eq : Captured.body_1 = body := Option.some.inj found
    subst body
    exact safe2 found rfl rfl fun a b ha hb =>
      ⟨_, scan_range_start _ _ ha hb⟩
  · have eq : Captured.body_2 = body := Option.some.inj found
    subst body
    exact safe3 found rfl rfl fun a b c ha hb hc =>
      ⟨_, scan_range_end _ _ _ ha hb hc⟩
  · have eq : Captured.body_3 = body := Option.some.inj found
    subst body
    exact safe3 found rfl rfl fun a b c ha hb hc =>
      ⟨_, col_major_to_row_major _ _ _ ha hb hc⟩
  · have eq : Captured.body_4 = body := Option.some.inj found
    subst body
    exact safe2 found rfl rfl fun a b ha hb =>
      ⟨_, ping_pong_src _ _ ha hb⟩
  · have eq : Captured.body_5 = body := Option.some.inj found
    subst body
    exact safe2 found rfl rfl fun a b ha hb =>
      ⟨_, ping_pong_dst _ _ ha hb⟩
  · have eq : Captured.body_6 = body := Option.some.inj found
    subst body
    exact safe3 found rfl rfl fun a b c ha hb hc =>
      ⟨_, selected_xy_slots_in_bounds _ _ _ ha hb hc⟩
  · have eq : Captured.body_7 = body := Option.some.inj found
    subst body
    exact safe1 found rfl rfl fun a ha =>
      ⟨_, neon_pyr_next_load_end _ ha⟩
  · have eq : Captured.body_8 = body := Option.some.inj found
    subst body
    exact safe1 found rfl rfl fun a ha =>
      ⟨_, neon_pyr_out_end _ ha⟩
  · have eq : Captured.body_9 = body := Option.some.inj found
    subst body
    exact safe2 found rfl rfl fun a b ha hb =>
      ⟨_, window_block_end _ _ ha hb⟩
  · have eq : Captured.body_10 = body := Option.some.inj found
    subst body
    exact safe5 found rfl rfl fun a b c d e ha hb hc hd he =>
      ⟨_, marg_split_conservation _ _ _ _ _ ha hb hc hd he⟩
  · cases found

-- Client arithmetic, independent of the execution traces.
theorem linear {y rows x w : Nat} (hy : y < rows) (hx : x < w) :
    y * w + x < rows * w := by
  have h := Nat.mul_le_mul_right w hy
  rw [Nat.succ_mul] at h
  omega


theorem scan : Scan prog := by
  have lim : limit = 4294967296 := rfl
  intro cells pos cap
  let k := (cells + 63) / 64
  have hk : Chunk cells k := by
    unfold Chunk k
    exact ⟨by omega, by omega, by omega, by omega⟩
  have kp := hk.1
  have ks := hk.2.1
  have cover := hk.2.2.1
  have chunk := scan_chunk_size cells (by omega)
  rw [Nat.mod_eq_of_lt (show cells + 63 < limit by omega)] at chunk
  refine ⟨k, fun u => u*k, fun u => min (u*k+k) cells, chunk, hk, ?_, ?_⟩
  · intro u hu
    dsimp only
    have bound := Nat.mul_le_mul_right k hu
    rw [Nat.succ_mul] at bound
    have lo := scan_range_start u k (by omega) (by omega)
    have hi := scan_range_end (u*k) k cells (by omega) (by omega) (by omega)
    rw [Nat.mod_eq_of_lt (show u*k < limit by omega)] at lo
    rw [Nat.mod_eq_of_lt (show u*k+k < limit by omega)] at hi
    refine ⟨lo, ?_, rfl, by omega, rfl, Nat.min_le_right _ _, ?_⟩
    · split at hi
      · rw [Nat.min_eq_left (by omega)]
        exact hi
      · rw [Nat.min_eq_right (by omega)]
        exact hi
    · intro eq
      subst u
      omega
  · intro r hr
    refine ⟨r/k, (Nat.div_lt_iff_lt_mul kp).mpr (Nat.lt_of_lt_of_le hr cover), ?_⟩
    intro u _
    dsimp only
    constructor
    · intro h
      exact (Nat.div_eq_of_lt_le h.1 (by rw [Nat.succ_mul]; omega)).symm
    · intro h
      subst u
      have upper := (Nat.div_lt_iff_lt_mul kp).mp (Nat.lt_succ_self (r/k))
      rw [Nat.succ_mul] at upper
      exact ⟨Nat.div_mul_le_self _ _, by omega⟩

theorem layout : Layout prog := by
  have lim : limit = 4294967296 := rfl
  intro rows cols hr hc size
  let f := fun r : Nat => r%rows*cols + r/rows
  have q (r : Nat) (h : r < rows*cols) : r/rows < cols :=
    (Nat.div_lt_iff_lt_mul hr).mpr (by rw [Nat.mul_comm]; exact h)
  have inverse (r : Nat) (h : r < rows*cols) : f r%cols*rows + f r/cols = r := by
    unfold f
    rw [Nat.mul_add_mod_self_right, Nat.mod_eq_of_lt (q r h),
      Nat.add_comm (r%rows*cols), Nat.add_mul_div_right _ _ hc, Nat.div_eq_of_lt (q r h),
      Nat.zero_add, Nat.div_add_mod']
  refine ⟨f, ?_, ?_⟩
  · intro r h
    have within := linear (Nat.mod_lt r hr) (q r h)
    have rs := Nat.mul_le_mul_left rows hc
    have cs := Nat.mul_le_mul_right cols hr
    rw [Nat.mul_one] at rs
    rw [Nat.one_mul] at cs
    have ret := col_major_to_row_major r rows cols (by omega) (by omega) (by omega)
    have fits := Nat.lt_trans within (by omega : rows*cols < limit)
    rw [ite_eq_right (by omega), Nat.mod_eq_of_lt (Nat.lt_of_le_of_lt (Nat.le_add_right _ _) fits),
      Nat.mod_eq_of_lt fits] at ret
    exact ⟨ret, rfl, within, inverse r h⟩
  · intro a b ha hb ne eq
    have inv := inverse a ha
    rw [eq, inverse b hb] at inv
    exact ne inv.symm

theorem buffers : Buffers prog := by
  have lim : limit = 4294967296 := rfl
  constructor
  · intro s u hs hu
    have a := ping_pong_src s u (by omega) (by omega)
    have b := ping_pong_dst s u (by omega) (by omega)
    rw [Nat.mod_eq_of_lt (show s%2*64 < limit by omega),
      Nat.mod_eq_of_lt (show s%2*64+u < limit by omega)] at a
    rw [Nat.mod_eq_of_lt (show (1-s%2)*64 < limit by omega),
      Nat.mod_eq_of_lt (show (1-s%2)*64+u < limit by omega)] at b
    refine ⟨_, _, a, b, rfl, rfl, by omega, by omega, ?_, by omega, ?_⟩
    · by_cases even : s%2 = 0 <;> omega
    · intro offset v ho hv
      by_cases even : s%2 = 0 <;> constructor <;> omega
  · intro a budget cells ha hb inside hc
    have ret := selected_xy_slots_in_bounds a budget cells (by omega) (by omega) (by omega)
    rw [Nat.mod_eq_of_lt (show a*2 < limit by omega),
      Nat.mod_eq_of_lt (show 1+a*2 < limit by omega)] at ret
    exact ⟨_, ret, rfl, by omega, by omega⟩

theorem pyramid : Pyramid prog := by
  have lim : limit = 4294967296 := rfl
  intro c x pos cap guard
  have load := neon_pyr_next_load_end c (by omega)
  have store := neon_pyr_out_end c (by omega)
  rw [Nat.mod_eq_of_lt (show 2*c < limit by omega),
    Nat.mod_eq_of_lt (show 2*c+14 < limit by omega)] at load
  rw [Nat.mod_eq_of_lt (show c+4 < limit by omega)] at store
  exact ⟨_, _, load, store, by omega, rfl, guard, by omega, by omega, by omega⟩

theorem window : Window prog := by
  constructor
  · intro off size fits
    have ret := window_block_end off size (by omega) (by omega)
    rw [Nat.mod_eq_of_lt fits] at ret
    exact ⟨_, ret, rfl, fits, by omega⟩
  · intro a b c d e
    dsimp only
    refine ⟨by omega, ?_⟩
    intro fits
    have ret := marg_split_conservation a b c d e (by omega) (by omega) (by omega)
      (by omega) (by omega)
    rw [Nat.mod_eq_of_lt (show a+d < limit by omega),
      Nat.mod_eq_of_lt (show 6*(a+d) < limit by omega),
      Nat.mod_eq_of_lt (show 15*c < limit by omega),
      Nat.mod_eq_of_lt (show 6*(a+d)+15*c < limit by omega),
      Nat.mod_eq_of_lt (show 6*b < limit by omega),
      Nat.mod_eq_of_lt (show 6*(a+d)+15*c+6*b < limit by omega),
      Nat.mod_eq_of_lt (show 9*d < limit by omega),
      Nat.mod_eq_of_lt (show 6*(a+d)+15*c+6*b+9*d < limit by omega),
      Nat.mod_eq_of_lt (show 15*e < limit by omega),
      Nat.mod_eq_of_lt (by omega)] at ret
    exact ret

public theorem verify : Expected.claim :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl, allSafe, scan, layout, buffers, pyramid, window⟩

end Proof
