module
prelude
public import Expected
import Anneal.MirSymExec.SymTree
import Anneal.NatBitwise
import Init.Data.Nat.Bitwise.Lemmas
import Init.Data.BitVec.Lemmas
import Init.Omega
set_option maxHeartbeats 300000
set_option maxRecDepth 4096

namespace Proof
open Trusted.MirAst Trusted.MirSemantics Anneal.MirWp Anneal.MirSymExec Anneal.MirTotal Spec


def arg (i : Nat) : SymScalar := .var i .i32 false
def lit (n : Nat) : SymScalar := .lit ⟨.i32, false, BitVec.ofNat 128 n⟩
def triple := [SymVal.scalar (arg 0), .scalar (arg 1), .scalar (arg 2)]
def packed : SymScalar :=
  .binOp .add (.binOp .add (.binOp .mul (.binOp .sub (lit 255) (arg 2)) (lit 16777216))
    (.binOp .mul (arg 1) (lit 4096))) (arg 0)

open Anneal.MirSymExecCall Anneal.MirSymExec.SymTree
theorem packRun : symProgRunSteps (entryProgForBody Captured.program 0) 23
    (symProgEntry 0 Captured.body_0 triple) = .ret (.scalar packed) [] := rfl

def one := [SymVal.scalar (arg 0)]
def col : SymScalar := .binOp .bitAnd (arg 0) (lit 4095)
def row : SymScalar := .binOp .bitAnd (.shift .shr (arg 0) (lit 12)) (lit 4095)
def contrast : SymScalar := .binOp .sub (lit 255) (.shift .shr (arg 0) (lit 24))
def splitTier : SymBool :=
  .bin .bitAnd (.cmp .gt (arg 0) (arg 2)) (.cmp .le (arg 1) (arg 2))

theorem xRun : symProgRunSteps (entryProgForBody Captured.program 1) 30
    (symProgEntry 1 Captured.body_1 one) = .ret (.scalar col) [] := rfl
theorem yRun : symProgRunSteps (entryProgForBody Captured.program 2) 30
    (symProgEntry 2 Captured.body_2 one) = .ret (.scalar row) [] := rfl
theorem sRun : symProgRunSteps (entryProgForBody Captured.program 3) 30
    (symProgEntry 3 Captured.body_3 one) = .ret (.scalar contrast) [] := rfl
theorem tierRun : symProgRunSteps (entryProgForBody Captured.program 4) 30
    (symProgEntry 4 Captured.body_4 triple) = .ret (.bool splitTier) [] := rfl

def env : List Val → SymEnv
  | [] => fun _ => .unit
  | a :: l => fun i => match i with
    | 0 => a
    | n+1 => env l n

def vars (w : IntWidth) : Nat → Nat → List SymVal
  | 0, _ => []
  | n+1, i => .scalar (.var i w false) :: vars w n (i+1)

theorem cover (w : IntWidth) (n : Nat) (xs : List Val)
    (h : checkArgsMatch xs (List.replicate n (.int w false)) = true)
    (e : SymEnv) (i : Nat) (he : ∀ j, e (i+j) = env xs j) :
    (vars w n i).map (SymVal.eval e) = xs := by
  induction n generalizing xs i with
  | zero =>
    have hx := checkArgsMatch_nil_iff.mp h
    exact hx.symm
  | succ n ih =>
    obtain ⟨a, l, rfl, ha, hl⟩ := checkArgsMatch_cons_iff.mp h
    obtain ⟨b, rfl, hb⟩ := checkVal_int_iff.mp ha
    have hi : e i = .scalar ⟨w, false, b⟩ := he 0
    have tail := ih l hl (i+1) (fun j => by rw [Nat.add_assoc, Nat.add_comm 1]; exact he (j+1))
    rw [vars, List.map_cons, tail]
    simp only [SymVal.eval, SymScalar.eval, hi, truncateBitsComp_eq, hb]

theorem run {i fuel : Nat} {b : Body} {a : List SymVal} {v : SymVal}
    (hb : Trusted.MirSemantics.getElem? Captured.program.bodies i = some b)
    (ha : BodyStaticAdmitted Captured.program b = true)
    (hr : symProgRunSteps (entryProgForBody Captured.program i) fuel
      (symProgEntry i b a) = .ret v [])
    (e : SymEnv) (xs : List Val) (hx : a.map (SymVal.eval e) = xs)
    (hv : ValidEntryArgs b xs) : returns Captured.program i xs (v.eval e) := by
  subst xs
  obtain ⟨_, h, t, p⟩ := symProgRunSteps_entry_behavior hb ha e hv hr rfl
  exact ⟨p _ rfl, t, h⟩

theorem safe {i fuel : Nat} {b : Body} {v : SymVal} {n : Nat}
    (hb : Trusted.MirSemantics.getElem? Captured.program.bodies i = some b)
    (ha : BodyStaticAdmitted Captured.program b = true)
    (ht : (b.locals.drop 1).take b.argumentCount = List.replicate n (.int .i32 false))
    (hr : symProgRunSteps (entryProgForBody Captured.program i) fuel
      (symProgEntry i b (vars .i32 n 0)) = .ret v []) :
    BodyVerified Captured.program i b (specs.safety b.identity) := by
  refine ⟨hb, ha, ?_⟩
  intro xs hv _
  have hc := hv
  unfold ValidEntryArgs at hc
  rw [ht] at hc
  exact (run hb ha hr (env xs) xs (cover _ _ _ hc _ 0 (by intro j; rw [Nat.zero_add])) hv).1.1
def sv (n : Nat) : ScalarVal := ⟨.i32, false, BitVec.ofNat 128 n⟩

theorem natEq {n : Nat} (h : n < 4294967296) :
    (BitVec.ofNat 128 n).toNat = n := Nat.mod_eq_of_lt (by omega)

theorem small {n : Nat} (h : n < 4294967296) :
    (BitVec.ofNat 128 n).toNat < intWidthModulus .i32 := by rw [natEq h]; exact h

theorem input {e : SymEnv} {i n : Nat} (he : e i = word n) (h : n < 4294967296) :
    (arg i).eval e = sv n := by
  simp only [arg, SymScalar.eval, he, word, truncateBitsComp_eq, truncateBits_of_toNat_lt (small h), sv]

theorem constEval (e : SymEnv) {n : Nat} (h : n < 4294967296) :
    (lit n).eval e = sv n := by
  simp only [lit, SymScalar.eval, truncateBitsComp_eq, truncateBits_of_toNat_lt (small h), sv]

theorem good {n : Nat} (h : n < 4294967296) :
    checkVal (word n) (.int .i32 false) = true :=
  checkVal_scalar_of_toNat_lt (small h)

theorem evadd {e : SymEnv} {a b : SymScalar} {x y : Nat}
    (ha : a.eval e = sv x) (hb : b.eval e = sv y)
    (hx : x < 4294967296) (hy : y < 4294967296) (h : x + y < 4294967296) :
    (SymScalar.binOp .add a b).eval e = sv (x + y) := by
  rw [SymScalar.eval, ha, hb, evalBinOpComp_eq]
  unfold sv
  rw [evalBinOp_add_unsigned_eq .i32 (small hx) (small hy), natEq hx, natEq hy]
  have hm : Nat.mod (x + y) (intWidthModulus .i32) = x + y := Nat.mod_eq_of_lt h
  rw [hm]

theorem evsub {e : SymEnv} {a b : SymScalar} {x y : Nat}
    (ha : a.eval e = sv x) (hb : b.eval e = sv y)
    (hx : x < 4294967296) (hy : y < 4294967296) (h : y ≤ x) :
    (SymScalar.binOp .sub a b).eval e = sv (x - y) := by
  rw [SymScalar.eval, ha, hb, evalBinOpComp_eq]
  unfold sv
  rw [evalBinOp_sub_unsigned_eq .i32 (small hx) (small hy), natEq hx, natEq hy]
  have hm : Nat.mod (x + (intWidthModulus .i32 - y)) (intWidthModulus .i32) = x - y := by
    change (x + (4294967296 - y)) % 4294967296 = x - y
    omega
  rw [hm]

theorem evmul {e : SymEnv} {a b : SymScalar} {x y : Nat}
    (ha : a.eval e = sv x) (hb : b.eval e = sv y)
    (hx : x < 4294967296) (hy : y < 4294967296) (h : x * y < 4294967296) :
    (SymScalar.binOp .mul a b).eval e = sv (x * y) := by
  rw [SymScalar.eval, ha, hb, evalBinOpComp_eq]
  unfold sv
  rw [evalBinOp_mul_unsigned_eq .i32 (small hx) (small hy), natEq hx, natEq hy]
  have hm : Nat.mod (x * y) (intWidthModulus .i32) = x * y := Nat.mod_eq_of_lt h
  rw [hm]

theorem evbitAnd {e : SymEnv} {a b : SymScalar} {x y : Nat}
    (ha : a.eval e = sv x) (hb : b.eval e = sv y)
    (hx : x < 4294967296) (hy : y < 4294967296) (h : y = 4095) :
    (SymScalar.binOp .bitAnd a b).eval e = sv (x % 4096) := by
  subst y
  rw [SymScalar.eval, ha, hb, evalBinOpComp_eq]
  unfold sv
  rw [evalBinOp_bitAnd_eq .i32 false _ _ (small hx) (small hy), natEq hx, natEq hy]
  have hm : Nat.land x 4095 = x % 4096 := Anneal.NatBitwise.land_two_pow_sub_one_eq_mod x 12
  rw [hm, truncateBits_of_toNat_lt (small (show x % 4096 < 4294967296 by omega))]

theorem evshr {e : SymEnv} {a b : SymScalar} {x y : Nat}
    (ha : a.eval e = sv x) (hb : b.eval e = sv y)
    (hx : x < 4294967296) (hy : y < 4294967296) (h : y < 32) :
    (SymScalar.shift .shr a b).eval e = sv (x / 2^y) := by
  rw [SymScalar.eval, ha, hb, evalBinOpComp_eq]
  unfold sv
  rw [evalBinOp_shr_unsigned_eq .i32 .i32 (small hx) (small hy), natEq hx, natEq hy]
  have hm : Nat.mod y (IntWidth.bitWidth .i32) = y := Nat.mod_eq_of_lt h
  rw [hm]
  change sv (x >>> y) = sv (x / 2^y)
  rw [Nat.shiftRight_eq_div_pow]

theorem evgt {e : SymEnv} {a b : SymScalar} {x y : Nat}
    (ha : a.eval e = sv x) (hb : b.eval e = sv y)
    (hx : x < 4294967296) (hy : y < 4294967296) :
    (SymBool.cmp .gt a b).eval e = decide (x > y) := by
  rw [SymBool.eval, ha, hb, evalBinOpComp_eq]
  unfold sv
  have hc : evalBinOp .gt (word x) (word y) = .ok (.bool (decide (x > y))) := by
    change Except.ok (Val.bool (decide (decodeScalar (sv x) > decodeScalar (sv y)))) = _
    unfold sv
    rw [decodeScalar_unsigned_of_lt (small hx), decodeScalar_unsigned_of_lt (small hy), natEq hx, natEq hy]
    simp [GT.gt]
  unfold word at hc
  rw [hc]

theorem evle {e : SymEnv} {a b : SymScalar} {x y : Nat}
    (ha : a.eval e = sv x) (hb : b.eval e = sv y)
    (hx : x < 4294967296) (hy : y < 4294967296) :
    (SymBool.cmp .le a b).eval e = decide (x ≤ y) := by
  rw [SymBool.eval, ha, hb, evalBinOpComp_eq]
  unfold sv
  have hc : evalBinOp .le (word x) (word y) = .ok (.bool (decide (x ≤ y))) := by
    change Except.ok (Val.bool (decide (decodeScalar (sv x) ≤ decodeScalar (sv y)))) = _
    unfold sv
    rw [decodeScalar_unsigned_of_lt (small hx), decodeScalar_unsigned_of_lt (small hy), natEq hx, natEq hy]
    simp [GT.gt]
  unfold word at hc
  rw [hc]

def key (x y s : Nat) := (255 - s) * 16777216 + y * 4096 + x

theorem order (x y s a b t : Nat) (h : valid x y s) (k : valid a b t) :
    key x y s < key a b t ↔ s > t ∨ (s = t ∧ (y < b ∨ (y = b ∧ x < a))) := by
  unfold valid at *
  unfold key
  omega

theorem single {i : Nat} {b : Body} {v : SymScalar}
    (hb : Trusted.MirSemantics.getElem? Captured.program.bodies i = some b)
    (ha : BodyStaticAdmitted Captured.program b = true)
    (ht : (b.locals.drop 1).take b.argumentCount = [.int .i32 false])
    (hr : symProgRunSteps (entryProgForBody Captured.program i) 30
      (symProgEntry i b one) = .ret (.scalar v) [])
    {k n : Nat} (hk : k < 4294967296)
    (he : ∀ e, (arg 0).eval e = sv k → v.eval e = sv n) :
    returns Captured.program i [word k] (word n) := by
  let e := env [word k]
  have hi := input (e := e) (i := 0) rfl hk
  have hv : ValidEntryArgs b [word k] := by
    unfold ValidEntryArgs
    rw [ht, checkArgsMatch, good hk]
    rfl
  have r := run hb ha hr e [word k] (by
    change [Val.scalar ((arg 0).eval e)] = _
    rw [hi]; rfl) hv
  rw [SymVal.eval, he e hi] at r
  exact r

theorem three {i fuel : Nat} {b : Body} {v : SymVal}
    (hb : Trusted.MirSemantics.getElem? Captured.program.bodies i = some b)
    (ha : BodyStaticAdmitted Captured.program b = true)
    (ht : (b.locals.drop 1).take b.argumentCount = List.replicate 3 (.int .i32 false))
    (hr : symProgRunSteps (entryProgForBody Captured.program i) fuel
      (symProgEntry i b triple) = .ret v [])
    {x y z : Nat} {out : Val} (hx : x < 4294967296) (hy : y < 4294967296) (hz : z < 4294967296)
    (he : ∀ e, (arg 0).eval e = sv x → (arg 1).eval e = sv y → (arg 2).eval e = sv z →
      v.eval e = out) :
    returns Captured.program i [word x, word y, word z] out := by
  let xs := [word x, word y, word z]
  have hv : checkArgsMatch xs (List.replicate 3 (.int .i32 false)) = true := by
    change (checkVal (word x) (.int .i32 false) && (checkVal (word y) (.int .i32 false) &&
      (checkVal (word z) (.int .i32 false) && true))) = true
    rw [good hx, good hy, good hz]; rfl
  have r := run hb ha hr (env xs) xs (cover _ _ _ hv _ 0 (by intro j; rw [Nat.zero_add]))
    (by unfold ValidEntryArgs; rw [ht]; exact hv)
  rw [he _ (input rfl hx) (input rfl hy) (input rfl hz)] at r
  exact r

theorem result : contract Captured.program := by
  refine ⟨key, ?_, order, ?_⟩
  · intro x y s h
    unfold valid at h
    have hk : key x y s < 4294967296 := by unfold key; omega
    refine ⟨three rfl rfl rfl packRun (by omega) (by omega) (by omega) ?_,
      by unfold key; omega, single rfl rfl rfl xRun hk ?_,
      single rfl rfl rfl yRun hk ?_, single rfl rfl rfl sRun hk ?_⟩
    · intro e a b c
      have d := evsub (constEval e (n := 255) (by decide)) c (by decide) (by omega) (by omega)
      have m := evmul d (constEval e (n := 16777216) (by decide)) (by omega) (by decide) (by omega)
      have n := evmul b (constEval e (n := 4096) (by decide)) (by omega) (by decide) (by omega)
      exact congrArg Val.scalar (evadd (evadd m n (by omega) (by omega) (by omega)) a
        (by omega) (by omega) hk)
    · intro e a
      have q := evbitAnd a (constEval e (n := 4095) (by decide)) hk (by decide) rfl
      rw [show key x y s % 4096 = x by unfold key; omega] at q
      exact q
    · intro e a
      have d := evshr a (constEval e (n := 12) (by decide)) hk (by decide) (by decide)
      have q := evbitAnd d (constEval e (n := 4095) (by decide)) (by omega) (by decide) rfl
      rw [show key x y s / 2^12 % 4096 = y by unfold key; omega] at q
      exact q
    · intro e a
      have d := evshr a (constEval e (n := 24) (by decide)) hk (by decide) (by decide)
      have q := evsub (constEval e (n := 255) (by decide)) d (by decide) (by omega) (by omega)
      rw [show 255 - key x y s / 2^24 = s by unfold key; omega] at q
      exact q
  · intro h l t hh hl ht
    refine ⟨three rfl rfl rfl tierRun (by omega) (by omega) (by omega) ?_, ?_⟩
    · intro e a b c
      unfold splitTier
      rw [SymVal.eval, SymBool.eval, evgt a c (by omega) (by omega), evle b c (by omega) (by omega)]
      rfl
    · intro h1 h2 x y a b v w
      exact (order _ _ _ _ _ _ v w).mpr (.inl (by omega))

public theorem verify : Expected.claim := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, rfl, ?_, result⟩
  have all : BodiesVerified Captured.program specs 0 Captured.program.bodies :=
    ⟨safe (n := 3) rfl rfl rfl packRun, safe (n := 1) rfl rfl rfl xRun,
     safe (n := 1) rfl rfl rfl yRun, safe (n := 1) rfl rfl rfl sRun,
     safe (n := 3) rfl rfl rfl tierRun, True.intro⟩
  intro i b hb
  have h := bodiesVerified_getElem all i b hb
  rw [Nat.zero_add] at h
  exact h
end Proof
