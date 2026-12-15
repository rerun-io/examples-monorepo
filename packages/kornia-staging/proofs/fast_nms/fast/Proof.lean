module
prelude
public import Support
public import Init.ByCases
public import Init.Classical
public import Anneal.MirSymExec.SymTree
public import Init.Omega
public import Init.Data.BitVec.Lemmas
public import Init.Data.List.Lemmas
set_option maxHeartbeats 1500000
set_option maxRecDepth 8192
@[expose] public section
namespace Proof
open Scalar
open Trusted.MirAst Trusted.MirSemantics Anneal.MirWp Anneal.MirSymExec Anneal.MirTotal
open Anneal.MirSymExecCall Anneal.MirSymExec.SymTree Spec

def x (i : Nat) : SymScalar := .var i .i8 false

def v (i : Nat) : SymVal := .scalar (x i)

def zero : SymVal := .conc (byte 0)

def test (a b : Nat) : SymBool := .cmp .gt (x a) (x b)

def wide (i : Nat) : SymScalar := .cast .i32 false (x i)

def hit (i j : Nat) : SymBool := .cmp .gt (wide i) (.binOp .add (wide j) (wide 5))

def pair (i j k l : Nat) : SymBool := .bin .bitOr (hit i j) (hit k l)

def card : SymBool := .bin .bitOr
  (.bin .bitAnd (pair 1 0 3 0) (pair 2 0 4 0))
  (.bin .bitAnd (pair 0 1 0 3) (pair 0 2 0 4))

-- Name each call result with a fresh symbolic variable. SymTreeHolds

-- requires a proof of the callee's behavior at every such binding.

def cut (id : Nat) : SymCallCut :=
  ⟨id, fun args => match args with
    | .scalar (.var a _ _) :: .scalar (.var b _ _) :: _ =>
      some (v (100*id + 2*a + b), [])
    | _ => none⟩

def cuts := [cut 2, cut 3, cut 4, cut 5, cut 6, cut 7, cut 8]

def args0 := [v 0,v 1,v 2,v 3,v 4,v 5]

def tree0 : SymPathTree :=
  .ret (.bool card) []

def args1 := [v 0,v 1,v 2,v 3,v 4,v 5,v 6,v 7,v 8,v 9,v 10,v 11,v 12,v 13,v 14,v 15,v 16,v 17]

def tree1 : SymPathTree :=
  .callCut 2 [v 0,v 1,v 2,v 3,v 4,v 5,v 6,v 7,v 8,v 9,v 10,v 11,v 12] (v 201) (
  .callCut 2 [v 0,v 5,v 6,v 7,v 8,v 9,v 10,v 11,v 12,v 13,v 14,v 15,v 16] (v 205) (
  .callCut 3 [v 201,v 205] (v 907) (
  .callCut 2 [v 0,v 9,v 10,v 11,v 12,v 13,v 14,v 15,v 16,v 1,v 2,v 3,v 4] (v 209) (
  .callCut 2 [v 0,v 13,v 14,v 15,v 16,v 1,v 2,v 3,v 4,v 5,v 6,v 7,v 8] (v 213) (
  .callCut 3 [v 209,v 213] (v 931) (
  .callCut 3 [v 907,v 931] (v 3045) (
  .splitBool (test 3045 17) (.ret zero []) (.ret (v 3045) []))))))))

def args2 := [v 0,v 1,v 2,v 3,v 4,v 5,v 6,v 7,v 8,v 9,v 10,v 11,v 12]

def tree2 : SymPathTree :=
  .callCut 4 [v 0,v 1,v 2,v 3,v 4,v 5,v 6,v 7,v 8,v 9] (v 401) (
  .callCut 4 [v 0,v 2,v 3,v 4,v 5,v 6,v 7,v 8,v 9,v 10] (v 402) (
  .callCut 3 [v 401,v 402] (v 1504) (
  .callCut 4 [v 0,v 3,v 4,v 5,v 6,v 7,v 8,v 9,v 10,v 11] (v 403) (
  .callCut 4 [v 0,v 4,v 5,v 6,v 7,v 8,v 9,v 10,v 11,v 12] (v 404) (
  .callCut 3 [v 403,v 404] (v 1510) (
  .callCut 3 [v 1504,v 1510] (v 4818) (
  .ret (v 4818) [])))))))

def args3 := [v 0,v 1]

def tree3 : SymPathTree :=
  .splitBool (test 0 1) (.ret (v 1) []) (.ret (v 0) [])

def args4 := [v 0,v 1,v 2,v 3,v 4,v 5,v 6,v 7,v 8,v 9]

def tree4 : SymPathTree :=
  .callCut 5 [v 1,v 2,v 3,v 4,v 5,v 6,v 7,v 8,v 9] (v 504) (
  .callCut 6 [v 1,v 2,v 3,v 4,v 5,v 6,v 7,v 8,v 9] (v 604) (
  .callCut 7 [v 504,v 0] (v 1708) (
  .callCut 7 [v 0,v 604] (v 1304) (
  .callCut 3 [v 1708,v 1304] (v 5020) (
  .ret (v 5020) [])))))

def args5 := [v 0,v 1,v 2,v 3,v 4,v 5,v 6,v 7,v 8]

def tree5 : SymPathTree :=
  .callCut 8 [v 0,v 1] (v 801) (
  .callCut 8 [v 2,v 3] (v 807) (
  .callCut 8 [v 801,v 807] (v 3209) (
  .callCut 8 [v 4,v 5] (v 813) (
  .callCut 8 [v 7,v 8] (v 822) (
  .callCut 8 [v 6,v 822] (v 1634) (
  .callCut 8 [v 813,v 1634] (v 4060) (
  .callCut 8 [v 3209,v 4060] (v 11278) (
  .ret (v 11278) []))))))))

def args6 := [v 0,v 1,v 2,v 3,v 4,v 5,v 6,v 7,v 8]

def tree6 : SymPathTree :=
  .callCut 3 [v 0,v 1] (v 301) (
  .callCut 3 [v 2,v 3] (v 307) (
  .callCut 3 [v 301,v 307] (v 1209) (
  .callCut 3 [v 4,v 5] (v 313) (
  .callCut 3 [v 7,v 8] (v 322) (
  .callCut 3 [v 6,v 322] (v 634) (
  .callCut 3 [v 313,v 634] (v 1560) (
  .callCut 3 [v 1209,v 1560] (v 4278) (
  .ret (v 4278) []))))))))

def args7 := [v 0,v 1]

def tree7 : SymPathTree :=
  .splitBool (test 0 1) (.ret zero []) (.ret (.scalar (.binOp .sub (x 0) (x 1))) [])

def args8 := [v 0,v 1]

def tree8 : SymPathTree :=
  .splitBool (test 0 1) (.ret (v 0) []) (.ret (v 1) [])

theorem trace3 : symProgExecTree (entryProgForBody Captured.program 3) cuts 200
    (symProgEntry 3 Captured.body_3 args3) = some tree3 := rfl

theorem trace7 : symProgExecTree (entryProgForBody Captured.program 7) cuts 200
    (symProgEntry 7 Captured.body_7 args7) = some tree7 := rfl

theorem trace8 : symProgExecTree (entryProgForBody Captured.program 8) cuts 200
    (symProgEntry 8 Captured.body_8 args8) = some tree8 := rfl

theorem trace5 : symProgExecTree (entryProgForBody Captured.program 5) cuts 200
    (symProgEntry 5 Captured.body_5 args5) = some tree5 := rfl

theorem trace6 : symProgExecTree (entryProgForBody Captured.program 6) cuts 200
    (symProgEntry 6 Captured.body_6 args6) = some tree6 := rfl

theorem trace4 : symProgExecTree (entryProgForBody Captured.program 4) cuts 200
    (symProgEntry 4 Captured.body_4 args4) = some tree4 := rfl

theorem trace2 : symProgExecTree (entryProgForBody Captured.program 2) cuts 200
    (symProgEntry 2 Captured.body_2 args2) = some tree2 := rfl

theorem trace1 : symProgExecTree (entryProgForBody Captured.program 1) cuts 200
    (symProgEntry 1 Captured.body_1 args1) = some tree1 := rfl

theorem trace0 : symProgExecTree (entryProgForBody Captured.program 0) cuts 200
    (symProgEntry 0 Captured.body_0 args0) = some tree0 := rfl

def sc (w : IntWidth) (n : Nat) : ScalarVal := ⟨w,false,BitVec.ofNat 128 n⟩

theorem natEq {n : Nat} (h : n < 512) :
    (BitVec.ofNat 128 n).toNat = n := Nat.mod_eq_of_lt (by omega)

theorem small (n : Byte) :
    (BitVec.ofNat 128 n.val).toNat < intWidthModulus .i8 := by
  rw [natEq (by omega)]
  exact n.isLt

theorem good (n : Byte) : checkVal (byte n) (.int .i8 false) = true :=
  checkVal_scalar_of_toNat_lt (small n)

def env (f : Nat → Byte) : SymEnv := fun i => byte (f i)

theorem readVar (f : Nat → Byte) (i : Nat) :
    (x i).eval (env f) = sc .i8 (f i).val := by
  simp only [x, SymScalar.eval, env, byte, truncateBitsComp_eq, truncateBits_of_toNat_lt (small (f i)), sc]

theorem readVal (f : Nat → Byte) (i : Nat) : (v i).eval (env f) = byte (f i) :=
  congrArg Val.scalar (readVar f i)

theorem greater {e : SymEnv} {a b : SymScalar} {w : IntWidth} {m n : Nat}
    (ha : a.eval e = sc w m) (hb : b.eval e = sc w n)
    (hm : m < intWidthModulus w) (hn : n < intWidthModulus w)
    (h : m < 512) (k : n < 512) :
    (SymBool.cmp .gt a b).eval e = decide (m > n) := by
  rw [SymBool.eval, ha, hb, evalBinOpComp_eq]
  have hc : evalBinOp .gt (.scalar (sc w m)) (.scalar (sc w n)) = .ok (.bool (decide (m > n))) := by
    have cmp : evalBinOp .gt (.scalar (sc w m)) (.scalar (sc w n)) =
        Except.ok (Val.bool (decide (decodeScalar (sc w m) > decodeScalar (sc w n)))) := by
      cases w <;> rfl
    rw [cmp]
    unfold sc
    rw [decodeScalar_unsigned_of_lt (b := BitVec.ofNat 128 m) (by rw [natEq h]; exact hm),
        decodeScalar_unsigned_of_lt (b := BitVec.ofNat 128 n) (by rw [natEq k]; exact hn), natEq h, natEq k]
    simp [GT.gt]
  rw [hc]

theorem testVal (f : Nat → Byte) (i j : Nat) :
    (test i j).eval (env f) = decide ((f i).val > (f j).val) :=
  greater (readVar f i) (readVar f j) (f i).isLt (f j).isLt (by omega) (by omega)

def top (a b : Byte) : Byte := ⟨Nat.max a.val b.val,by dsimp only [Nat.max]; omega⟩

def bot (a b : Byte) : Byte := ⟨Nat.min a.val b.val,by dsimp only [Nat.min]; omega⟩

def diff (a b : Byte) : Byte := ⟨gap a.val b.val,by unfold gap; split <;> omega⟩

def above (a b : Byte) : Byte := if a.val > b.val then a else 0

theorem subtract (f : Nat → Byte) (h : (f 0).val > (f 1).val) :
    (SymVal.scalar (.binOp .sub (x 0) (x 1))).eval (env f) = byte (diff (f 0) (f 1)) := by
  rw [SymVal.eval, SymScalar.eval, readVar, readVar, evalBinOpComp_eq]
  unfold sc
  rw [evalBinOp_sub_unsigned_eq .i8 (small (f 0)) (small (f 1)), natEq (by omega), natEq (by omega)]
  have hm : Nat.mod ((f 0).val + (intWidthModulus .i8 - (f 1).val)) (intWidthModulus .i8) =
      (diff (f 0) (f 1)).val := by
    change ((f 0).val + (256 - (f 1).val)) % 256 = gap (f 0).val (f 1).val
    unfold gap
    split <;> omega
  rw [hm]
  rfl

theorem widened (f : Nat → Byte) (i : Nat) :
    (wide i).eval (env f) = sc .i32 (f i).val := by
  unfold wide
  rw [SymScalar.eval, readVar, evalIntToIntCastComp_eq]
  unfold sc
  rw [evalIntToIntCast_unsigned, natEq (by omega)]
  have hm : Nat.mod (f i).val (intWidthModulus .i8) = (f i).val := Nat.mod_eq_of_lt (f i).isLt
  have hn : Nat.mod (f i).val (intWidthModulus .i32) = (f i).val :=
    Nat.mod_eq_of_lt (show (f i).val < 4294967296 by omega)
  rw [hm, hn]

theorem hitVal (f : Nat → Byte) (i j : Nat) :
    (hit i j).eval (env f) = decide ((f i).val > (f j).val + (f 5).val) := by
  have lim (a : Byte) : (BitVec.ofNat 128 a.val).toNat < intWidthModulus .i32 :=
    Nat.lt_trans (small a) (by decide)
  have hs : (SymScalar.binOp .add (wide j) (wide 5)).eval (env f) =
      sc .i32 ((f j).val + (f 5).val) := by
    rw [SymScalar.eval, widened, widened, evalBinOpComp_eq]
    unfold sc
    rw [evalBinOp_add_unsigned_eq .i32 (lim _) (lim _), natEq (by omega), natEq (by omega)]
    have hm : Nat.mod ((f j).val + (f 5).val) (intWidthModulus .i32) = (f j).val + (f 5).val :=
      Nat.mod_eq_of_lt (show (f j).val + (f 5).val < 4294967296 by omega)
    rw [hm]
  exact greater (widened f i) hs (show (f i).val < 4294967296 by omega)
    (show (f j).val + (f 5).val < 4294967296 by omega) (by omega) (by omega)

theorem exec3 (a0 a1 : Byte) :
    returns Captured.program 3 [byte a0,byte a1]
      (byte (top a0 a1)) := by
  let F : Nat → Byte := fun k =>
    match k with
    | 0 => a0
    | 1 => a1
    | _ => 0
  refine total rfl rfl trace3 (env F) ?_ ?_ ?_
  · simp only [args3,List.map_cons,List.map_nil,readVal]
    rfl
  · change checkArgsMatch [byte a0,byte a1] [.int .i8 false,.int .i8 false] = true
    simp only [checkArgsMatch, good, Bool.true_and]
  · unfold tree3
    constructor
    · intro h
      rw [testVal] at h
      have hh := of_decide_eq_false h
      refine ⟨rfl,?_⟩
      change ¬ (a0.val > a1.val) at hh
      rw [readVal]
      change byte a1 = _
      apply congrArg byte
      apply Fin.ext
      unfold top
      dsimp only [Nat.max, Nat.min]
      omega
    · intro h
      rw [testVal] at h
      have hh := of_decide_eq_true h
      refine ⟨rfl,?_⟩
      change a0.val > a1.val at hh
      rw [readVal]
      change byte a0 = _
      apply congrArg byte
      apply Fin.ext
      unfold top
      dsimp only [Nat.max, Nat.min]
      omega

theorem exec8 (a0 a1 : Byte) :
    returns Captured.program 8 [byte a0,byte a1]
      (byte (bot a0 a1)) := by
  let F : Nat → Byte := fun k =>
    match k with
    | 0 => a0
    | 1 => a1
    | _ => 0
  refine total rfl rfl trace8 (env F) ?_ ?_ ?_
  · simp only [args8,List.map_cons,List.map_nil,readVal]
    rfl
  · change checkArgsMatch [byte a0,byte a1] [.int .i8 false,.int .i8 false] = true
    simp only [checkArgsMatch, good, Bool.true_and]
  · unfold tree8
    constructor
    · intro h
      rw [testVal] at h
      have hh := of_decide_eq_false h
      refine ⟨rfl,?_⟩
      change ¬ (a0.val > a1.val) at hh
      rw [readVal]
      change byte a0 = _
      apply congrArg byte
      apply Fin.ext
      unfold bot
      dsimp only [Nat.max, Nat.min]
      omega
    · intro h
      rw [testVal] at h
      have hh := of_decide_eq_true h
      refine ⟨rfl,?_⟩
      change a0.val > a1.val at hh
      rw [readVal]
      change byte a1 = _
      apply congrArg byte
      apply Fin.ext
      unfold bot
      dsimp only [Nat.max, Nat.min]
      omega

theorem exec7 (a0 a1 : Byte) :
    returns Captured.program 7 [byte a0,byte a1]
      (byte (diff a0 a1)) := by
  let F : Nat → Byte := fun k =>
    match k with
    | 0 => a0
    | 1 => a1
    | _ => 0
  refine total rfl rfl trace7 (env F) ?_ ?_ ?_
  · simp only [args7,List.map_cons,List.map_nil,readVal]
    rfl
  · change checkArgsMatch [byte a0,byte a1] [.int .i8 false,.int .i8 false] = true
    simp only [checkArgsMatch, good, Bool.true_and]
  · unfold tree7
    constructor
    · intro h
      rw [testVal] at h
      have hh := of_decide_eq_false h
      refine ⟨rfl,?_⟩
      change ¬ (a0.val > a1.val) at hh
      change byte 0 = _
      apply congrArg byte
      apply Fin.ext
      change 0 = gap a0.val a1.val
      unfold gap
      rw [ite_eq_right hh]
    · intro h
      rw [testVal] at h
      have hh := of_decide_eq_true h
      refine ⟨rfl,?_⟩
      exact subtract F hh

def least (a0 a1 a2 a3 a4 a5 a6 a7 a8 : Byte) : Byte :=
  let a9 := bot a0 a1
  let a10 := bot a2 a3
  let a11 := bot a9 a10
  let a12 := bot a4 a5
  let a13 := bot a7 a8
  let a14 := bot a6 a13
  let a15 := bot a12 a14
  let a16 := bot a11 a15
  a16

theorem exec5 (a0 a1 a2 a3 a4 a5 a6 a7 a8 : Byte) :
    returns Captured.program 5 [byte a0,byte a1,byte a2,byte a3,byte a4,byte a5,byte a6,byte a7,byte a8]
      (byte (least a0 a1 a2 a3 a4 a5 a6 a7 a8)) := by
  let a9 := bot a0 a1
  let a10 := bot a2 a3
  let a11 := bot a9 a10
  let a12 := bot a4 a5
  let a13 := bot a7 a8
  let a14 := bot a6 a13
  let a15 := bot a12 a14
  let a16 := bot a11 a15
  let F : Nat → Byte := fun k =>
    if k = 801 then a9 else
    if k = 807 then a10 else
    if k = 3209 then a11 else
    if k = 813 then a12 else
    if k = 822 then a13 else
    if k = 1634 then a14 else
    if k = 4060 then a15 else
    if k = 11278 then a16 else
    match k with
    | 0 => a0
    | 1 => a1
    | 2 => a2
    | 3 => a3
    | 4 => a4
    | 5 => a5
    | 6 => a6
    | 7 => a7
    | 8 => a8
    | _ => 0
  refine total rfl rfl trace5 (env F) ?_ ?_ ?_
  · simp only [args5,List.map_cons,List.map_nil,readVal]
    rfl
  · change checkArgsMatch [byte a0,byte a1,byte a2,byte a3,byte a4,byte a5,byte a6,byte a7,byte a8] [.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false] = true
    simp only [checkArgsMatch, good, Bool.true_and]
  · unfold tree5
    refine ⟨?_,?_⟩
    · simp only [List.map_cons,List.map_nil,readVal]
      exact (exec8 a0 a1).2.2
    refine ⟨?_,?_⟩
    · simp only [List.map_cons,List.map_nil,readVal]
      exact (exec8 a2 a3).2.2
    refine ⟨?_,?_⟩
    · simp only [List.map_cons,List.map_nil,readVal]
      exact (exec8 a9 a10).2.2
    refine ⟨?_,?_⟩
    · simp only [List.map_cons,List.map_nil,readVal]
      exact (exec8 a4 a5).2.2
    refine ⟨?_,?_⟩
    · simp only [List.map_cons,List.map_nil,readVal]
      exact (exec8 a7 a8).2.2
    refine ⟨?_,?_⟩
    · simp only [List.map_cons,List.map_nil,readVal]
      exact (exec8 a6 a13).2.2
    refine ⟨?_,?_⟩
    · simp only [List.map_cons,List.map_nil,readVal]
      exact (exec8 a12 a14).2.2
    refine ⟨?_,?_⟩
    · simp only [List.map_cons,List.map_nil,readVal]
      exact (exec8 a11 a15).2.2
    exact ⟨rfl, readVal F 11278⟩

def greatest (a0 a1 a2 a3 a4 a5 a6 a7 a8 : Byte) : Byte :=
  let a9 := top a0 a1
  let a10 := top a2 a3
  let a11 := top a9 a10
  let a12 := top a4 a5
  let a13 := top a7 a8
  let a14 := top a6 a13
  let a15 := top a12 a14
  let a16 := top a11 a15
  a16

theorem exec6 (a0 a1 a2 a3 a4 a5 a6 a7 a8 : Byte) :
    returns Captured.program 6 [byte a0,byte a1,byte a2,byte a3,byte a4,byte a5,byte a6,byte a7,byte a8]
      (byte (greatest a0 a1 a2 a3 a4 a5 a6 a7 a8)) := by
  let a9 := top a0 a1
  let a10 := top a2 a3
  let a11 := top a9 a10
  let a12 := top a4 a5
  let a13 := top a7 a8
  let a14 := top a6 a13
  let a15 := top a12 a14
  let a16 := top a11 a15
  let F : Nat → Byte := fun k =>
    if k = 301 then a9 else
    if k = 307 then a10 else
    if k = 1209 then a11 else
    if k = 313 then a12 else
    if k = 322 then a13 else
    if k = 634 then a14 else
    if k = 1560 then a15 else
    if k = 4278 then a16 else
    match k with
    | 0 => a0
    | 1 => a1
    | 2 => a2
    | 3 => a3
    | 4 => a4
    | 5 => a5
    | 6 => a6
    | 7 => a7
    | 8 => a8
    | _ => 0
  refine total rfl rfl trace6 (env F) ?_ ?_ ?_
  · simp only [args6,List.map_cons,List.map_nil,readVal]
    rfl
  · change checkArgsMatch [byte a0,byte a1,byte a2,byte a3,byte a4,byte a5,byte a6,byte a7,byte a8] [.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false] = true
    simp only [checkArgsMatch, good, Bool.true_and]
  · unfold tree6
    refine ⟨?_,?_⟩
    · simp only [List.map_cons,List.map_nil,readVal]
      exact (exec3 a0 a1).2.2
    refine ⟨?_,?_⟩
    · simp only [List.map_cons,List.map_nil,readVal]
      exact (exec3 a2 a3).2.2
    refine ⟨?_,?_⟩
    · simp only [List.map_cons,List.map_nil,readVal]
      exact (exec3 a9 a10).2.2
    refine ⟨?_,?_⟩
    · simp only [List.map_cons,List.map_nil,readVal]
      exact (exec3 a4 a5).2.2
    refine ⟨?_,?_⟩
    · simp only [List.map_cons,List.map_nil,readVal]
      exact (exec3 a7 a8).2.2
    refine ⟨?_,?_⟩
    · simp only [List.map_cons,List.map_nil,readVal]
      exact (exec3 a6 a13).2.2
    refine ⟨?_,?_⟩
    · simp only [List.map_cons,List.map_nil,readVal]
      exact (exec3 a12 a14).2.2
    refine ⟨?_,?_⟩
    · simp only [List.map_cons,List.map_nil,readVal]
      exact (exec3 a11 a15).2.2
    exact ⟨rfl, readVal F 4278⟩

def window (a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 : Byte) : Byte :=
  let a10 := least a1 a2 a3 a4 a5 a6 a7 a8 a9
  let a11 := greatest a1 a2 a3 a4 a5 a6 a7 a8 a9
  let a12 := diff a10 a0
  let a13 := diff a0 a11
  let a14 := top a12 a13
  a14

theorem exec4 (a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 : Byte) :
    returns Captured.program 4 [byte a0,byte a1,byte a2,byte a3,byte a4,byte a5,byte a6,byte a7,byte a8,byte a9]
      (byte (window a0 a1 a2 a3 a4 a5 a6 a7 a8 a9)) := by
  let a10 := least a1 a2 a3 a4 a5 a6 a7 a8 a9
  let a11 := greatest a1 a2 a3 a4 a5 a6 a7 a8 a9
  let a12 := diff a10 a0
  let a13 := diff a0 a11
  let a14 := top a12 a13
  let F : Nat → Byte := fun k =>
    if k = 504 then a10 else
    if k = 604 then a11 else
    if k = 1708 then a12 else
    if k = 1304 then a13 else
    if k = 5020 then a14 else
    match k with
    | 0 => a0
    | 1 => a1
    | 2 => a2
    | 3 => a3
    | 4 => a4
    | 5 => a5
    | 6 => a6
    | 7 => a7
    | 8 => a8
    | 9 => a9
    | _ => 0
  refine total rfl rfl trace4 (env F) ?_ ?_ ?_
  · simp only [args4,List.map_cons,List.map_nil,readVal]
    rfl
  · change checkArgsMatch [byte a0,byte a1,byte a2,byte a3,byte a4,byte a5,byte a6,byte a7,byte a8,byte a9] [.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false] = true
    simp only [checkArgsMatch, good, Bool.true_and]
  · unfold tree4
    refine ⟨?_,?_⟩
    · simp only [List.map_cons,List.map_nil,readVal]
      exact (exec5 a1 a2 a3 a4 a5 a6 a7 a8 a9).2.2
    refine ⟨?_,?_⟩
    · simp only [List.map_cons,List.map_nil,readVal]
      exact (exec6 a1 a2 a3 a4 a5 a6 a7 a8 a9).2.2
    refine ⟨?_,?_⟩
    · simp only [List.map_cons,List.map_nil,readVal]
      exact (exec7 a10 a0).2.2
    refine ⟨?_,?_⟩
    · simp only [List.map_cons,List.map_nil,readVal]
      exact (exec7 a0 a11).2.2
    refine ⟨?_,?_⟩
    · simp only [List.map_cons,List.map_nil,readVal]
      exact (exec3 a12 a13).2.2
    exact ⟨rfl, readVal F 5020⟩

def quarter (a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 : Byte) : Byte :=
  let a13 := window a0 a1 a2 a3 a4 a5 a6 a7 a8 a9
  let a14 := window a0 a2 a3 a4 a5 a6 a7 a8 a9 a10
  let a15 := top a13 a14
  let a16 := window a0 a3 a4 a5 a6 a7 a8 a9 a10 a11
  let a17 := window a0 a4 a5 a6 a7 a8 a9 a10 a11 a12
  let a18 := top a16 a17
  let a19 := top a15 a18
  a19

theorem exec2 (a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 : Byte) :
    returns Captured.program 2 [byte a0,byte a1,byte a2,byte a3,byte a4,byte a5,byte a6,byte a7,byte a8,byte a9,byte a10,byte a11,byte a12]
      (byte (quarter a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12)) := by
  let a13 := window a0 a1 a2 a3 a4 a5 a6 a7 a8 a9
  let a14 := window a0 a2 a3 a4 a5 a6 a7 a8 a9 a10
  let a15 := top a13 a14
  let a16 := window a0 a3 a4 a5 a6 a7 a8 a9 a10 a11
  let a17 := window a0 a4 a5 a6 a7 a8 a9 a10 a11 a12
  let a18 := top a16 a17
  let a19 := top a15 a18
  let F : Nat → Byte := fun k =>
    if k = 401 then a13 else
    if k = 402 then a14 else
    if k = 1504 then a15 else
    if k = 403 then a16 else
    if k = 404 then a17 else
    if k = 1510 then a18 else
    if k = 4818 then a19 else
    match k with
    | 0 => a0
    | 1 => a1
    | 2 => a2
    | 3 => a3
    | 4 => a4
    | 5 => a5
    | 6 => a6
    | 7 => a7
    | 8 => a8
    | 9 => a9
    | 10 => a10
    | 11 => a11
    | 12 => a12
    | _ => 0
  refine total rfl rfl trace2 (env F) ?_ ?_ ?_
  · simp only [args2,List.map_cons,List.map_nil,readVal]
    rfl
  · change checkArgsMatch [byte a0,byte a1,byte a2,byte a3,byte a4,byte a5,byte a6,byte a7,byte a8,byte a9,byte a10,byte a11,byte a12] [.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false] = true
    simp only [checkArgsMatch, good, Bool.true_and]
  · unfold tree2
    refine ⟨?_,?_⟩
    · simp only [List.map_cons,List.map_nil,readVal]
      exact (exec4 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9).2.2
    refine ⟨?_,?_⟩
    · simp only [List.map_cons,List.map_nil,readVal]
      exact (exec4 a0 a2 a3 a4 a5 a6 a7 a8 a9 a10).2.2
    refine ⟨?_,?_⟩
    · simp only [List.map_cons,List.map_nil,readVal]
      exact (exec3 a13 a14).2.2
    refine ⟨?_,?_⟩
    · simp only [List.map_cons,List.map_nil,readVal]
      exact (exec4 a0 a3 a4 a5 a6 a7 a8 a9 a10 a11).2.2
    refine ⟨?_,?_⟩
    · simp only [List.map_cons,List.map_nil,readVal]
      exact (exec4 a0 a4 a5 a6 a7 a8 a9 a10 a11 a12).2.2
    refine ⟨?_,?_⟩
    · simp only [List.map_cons,List.map_nil,readVal]
      exact (exec3 a16 a17).2.2
    refine ⟨?_,?_⟩
    · simp only [List.map_cons,List.map_nil,readVal]
      exact (exec3 a15 a18).2.2
    exact ⟨rfl, readVal F 4818⟩

def score (a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15 a16 a17 : Byte) : Byte :=
  let a18 := quarter a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12
  let a19 := quarter a0 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15 a16
  let a20 := top a18 a19
  let a21 := quarter a0 a9 a10 a11 a12 a13 a14 a15 a16 a1 a2 a3 a4
  let a22 := quarter a0 a13 a14 a15 a16 a1 a2 a3 a4 a5 a6 a7 a8
  let a23 := top a21 a22
  let a24 := top a20 a23
  above a24 a17

theorem exec1 (a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15 a16 a17 : Byte) :
    returns Captured.program 1 [byte a0,byte a1,byte a2,byte a3,byte a4,byte a5,byte a6,byte a7,byte a8,byte a9,byte a10,byte a11,byte a12,byte a13,byte a14,byte a15,byte a16,byte a17]
      (byte (score a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15 a16 a17)) := by
  let a18 := quarter a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12
  let a19 := quarter a0 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15 a16
  let a20 := top a18 a19
  let a21 := quarter a0 a9 a10 a11 a12 a13 a14 a15 a16 a1 a2 a3 a4
  let a22 := quarter a0 a13 a14 a15 a16 a1 a2 a3 a4 a5 a6 a7 a8
  let a23 := top a21 a22
  let a24 := top a20 a23
  let F : Nat → Byte := fun k =>
    if k = 201 then a18 else
    if k = 205 then a19 else
    if k = 907 then a20 else
    if k = 209 then a21 else
    if k = 213 then a22 else
    if k = 931 then a23 else
    if k = 3045 then a24 else
    match k with
    | 0 => a0
    | 1 => a1
    | 2 => a2
    | 3 => a3
    | 4 => a4
    | 5 => a5
    | 6 => a6
    | 7 => a7
    | 8 => a8
    | 9 => a9
    | 10 => a10
    | 11 => a11
    | 12 => a12
    | 13 => a13
    | 14 => a14
    | 15 => a15
    | 16 => a16
    | 17 => a17
    | _ => 0
  refine total rfl rfl trace1 (env F) ?_ ?_ ?_
  · simp only [args1,List.map_cons,List.map_nil,readVal]
    rfl
  · change checkArgsMatch [byte a0,byte a1,byte a2,byte a3,byte a4,byte a5,byte a6,byte a7,byte a8,byte a9,byte a10,byte a11,byte a12,byte a13,byte a14,byte a15,byte a16,byte a17] [.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false] = true
    simp only [checkArgsMatch, good, Bool.true_and]
  · unfold tree1
    refine ⟨?_,?_⟩
    · simp only [List.map_cons,List.map_nil,readVal]
      exact (exec2 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12).2.2
    refine ⟨?_,?_⟩
    · simp only [List.map_cons,List.map_nil,readVal]
      exact (exec2 a0 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15 a16).2.2
    refine ⟨?_,?_⟩
    · simp only [List.map_cons,List.map_nil,readVal]
      exact (exec3 a18 a19).2.2
    refine ⟨?_,?_⟩
    · simp only [List.map_cons,List.map_nil,readVal]
      exact (exec2 a0 a9 a10 a11 a12 a13 a14 a15 a16 a1 a2 a3 a4).2.2
    refine ⟨?_,?_⟩
    · simp only [List.map_cons,List.map_nil,readVal]
      exact (exec2 a0 a13 a14 a15 a16 a1 a2 a3 a4 a5 a6 a7 a8).2.2
    refine ⟨?_,?_⟩
    · simp only [List.map_cons,List.map_nil,readVal]
      exact (exec3 a21 a22).2.2
    refine ⟨?_,?_⟩
    · simp only [List.map_cons,List.map_nil,readVal]
      exact (exec3 a20 a23).2.2
    constructor
    · intro h
      rw [testVal] at h
      have hh := of_decide_eq_false h
      refine ⟨rfl,?_⟩
      change ¬ (a24.val > a17.val) at hh
      change byte 0 = byte (above a24 a17)
      unfold above
      rw [ite_eq_right hh]
    · intro h
      rw [testVal] at h
      have hh := of_decide_eq_true h
      refine ⟨rfl,?_⟩
      change a24.val > a17.val at hh
      rw [readVal]
      change byte a24 = byte (above a24 a17)
      unfold above
      rw [ite_eq_left hh]

def cardinal (a0 a1 a2 a3 a4 a5 : Byte) : Bool :=
  ((decide (a1.val > a0.val + a5.val) || decide (a3.val > a0.val + a5.val)) &&
   (decide (a2.val > a0.val + a5.val) || decide (a4.val > a0.val + a5.val))) ||
  ((decide (a0.val > a1.val + a5.val) || decide (a0.val > a3.val + a5.val)) &&
   (decide (a0.val > a2.val + a5.val) || decide (a0.val > a4.val + a5.val)))

theorem exec0 (a0 a1 a2 a3 a4 a5 : Byte) :
    returns Captured.program 0 [byte a0,byte a1,byte a2,byte a3,byte a4,byte a5]
      (Val.bool (cardinal a0 a1 a2 a3 a4 a5)) := by
  let F : Nat → Byte := fun k =>
    match k with
    | 0 => a0
    | 1 => a1
    | 2 => a2
    | 3 => a3
    | 4 => a4
    | 5 => a5
    | _ => 0
  refine total rfl rfl trace0 (env F) ?_ ?_ ?_
  · simp only [args0,List.map_cons,List.map_nil,readVal]
    rfl
  · change checkArgsMatch [byte a0,byte a1,byte a2,byte a3,byte a4,byte a5] [.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false] = true
    simp only [checkArgsMatch, good, Bool.true_and]
  · unfold tree0
    refine ⟨rfl,?_⟩
    change Val.bool (card.eval (env F)) = _
    simp only [card, pair, band, bor, hitVal]
    rfl

theorem safe0 : BodyVerified Captured.program 0 Captured.body_0
    (specs.safety Captured.body_0.identity) := by
  refine ⟨rfl,rfl,?_⟩
  intro xs h0 _
  change checkArgsMatch xs [.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false] = true at h0
  obtain ⟨a0, xs, rfl, h1⟩ := peel h0
  obtain ⟨a1, xs, rfl, h2⟩ := peel h1
  obtain ⟨a2, xs, rfl, h3⟩ := peel h2
  obtain ⟨a3, xs, rfl, h4⟩ := peel h3
  obtain ⟨a4, xs, rfl, h5⟩ := peel h4
  obtain ⟨a5, xs, rfl, h6⟩ := peel h5
  have ht := checkArgsMatch_nil_iff.mp h6
  subst xs
  exact (exec0 a0 a1 a2 a3 a4 a5).1.1

theorem safe1 : BodyVerified Captured.program 1 Captured.body_1
    (specs.safety Captured.body_1.identity) := by
  refine ⟨rfl,rfl,?_⟩
  intro xs h0 _
  change checkArgsMatch xs [.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false] = true at h0
  obtain ⟨a0, xs, rfl, h1⟩ := peel h0
  obtain ⟨a1, xs, rfl, h2⟩ := peel h1
  obtain ⟨a2, xs, rfl, h3⟩ := peel h2
  obtain ⟨a3, xs, rfl, h4⟩ := peel h3
  obtain ⟨a4, xs, rfl, h5⟩ := peel h4
  obtain ⟨a5, xs, rfl, h6⟩ := peel h5
  obtain ⟨a6, xs, rfl, h7⟩ := peel h6
  obtain ⟨a7, xs, rfl, h8⟩ := peel h7
  obtain ⟨a8, xs, rfl, h9⟩ := peel h8
  obtain ⟨a9, xs, rfl, h10⟩ := peel h9
  obtain ⟨a10, xs, rfl, h11⟩ := peel h10
  obtain ⟨a11, xs, rfl, h12⟩ := peel h11
  obtain ⟨a12, xs, rfl, h13⟩ := peel h12
  obtain ⟨a13, xs, rfl, h14⟩ := peel h13
  obtain ⟨a14, xs, rfl, h15⟩ := peel h14
  obtain ⟨a15, xs, rfl, h16⟩ := peel h15
  obtain ⟨a16, xs, rfl, h17⟩ := peel h16
  obtain ⟨a17, xs, rfl, h18⟩ := peel h17
  have ht := checkArgsMatch_nil_iff.mp h18
  subst xs
  exact (exec1 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15 a16 a17).1.1

theorem safe2 : BodyVerified Captured.program 2 Captured.body_2
    (specs.safety Captured.body_2.identity) := by
  refine ⟨rfl,rfl,?_⟩
  intro xs h0 _
  change checkArgsMatch xs [.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false] = true at h0
  obtain ⟨a0, xs, rfl, h1⟩ := peel h0
  obtain ⟨a1, xs, rfl, h2⟩ := peel h1
  obtain ⟨a2, xs, rfl, h3⟩ := peel h2
  obtain ⟨a3, xs, rfl, h4⟩ := peel h3
  obtain ⟨a4, xs, rfl, h5⟩ := peel h4
  obtain ⟨a5, xs, rfl, h6⟩ := peel h5
  obtain ⟨a6, xs, rfl, h7⟩ := peel h6
  obtain ⟨a7, xs, rfl, h8⟩ := peel h7
  obtain ⟨a8, xs, rfl, h9⟩ := peel h8
  obtain ⟨a9, xs, rfl, h10⟩ := peel h9
  obtain ⟨a10, xs, rfl, h11⟩ := peel h10
  obtain ⟨a11, xs, rfl, h12⟩ := peel h11
  obtain ⟨a12, xs, rfl, h13⟩ := peel h12
  have ht := checkArgsMatch_nil_iff.mp h13
  subst xs
  exact (exec2 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12).1.1

theorem safe3 : BodyVerified Captured.program 3 Captured.body_3
    (specs.safety Captured.body_3.identity) := by
  refine ⟨rfl,rfl,?_⟩
  intro xs h0 _
  change checkArgsMatch xs [.int .i8 false,.int .i8 false] = true at h0
  obtain ⟨a0, xs, rfl, h1⟩ := peel h0
  obtain ⟨a1, xs, rfl, h2⟩ := peel h1
  have ht := checkArgsMatch_nil_iff.mp h2
  subst xs
  exact (exec3 a0 a1).1.1

theorem safe4 : BodyVerified Captured.program 4 Captured.body_4
    (specs.safety Captured.body_4.identity) := by
  refine ⟨rfl,rfl,?_⟩
  intro xs h0 _
  change checkArgsMatch xs [.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false] = true at h0
  obtain ⟨a0, xs, rfl, h1⟩ := peel h0
  obtain ⟨a1, xs, rfl, h2⟩ := peel h1
  obtain ⟨a2, xs, rfl, h3⟩ := peel h2
  obtain ⟨a3, xs, rfl, h4⟩ := peel h3
  obtain ⟨a4, xs, rfl, h5⟩ := peel h4
  obtain ⟨a5, xs, rfl, h6⟩ := peel h5
  obtain ⟨a6, xs, rfl, h7⟩ := peel h6
  obtain ⟨a7, xs, rfl, h8⟩ := peel h7
  obtain ⟨a8, xs, rfl, h9⟩ := peel h8
  obtain ⟨a9, xs, rfl, h10⟩ := peel h9
  have ht := checkArgsMatch_nil_iff.mp h10
  subst xs
  exact (exec4 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9).1.1

theorem safe5 : BodyVerified Captured.program 5 Captured.body_5
    (specs.safety Captured.body_5.identity) := by
  refine ⟨rfl,rfl,?_⟩
  intro xs h0 _
  change checkArgsMatch xs [.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false] = true at h0
  obtain ⟨a0, xs, rfl, h1⟩ := peel h0
  obtain ⟨a1, xs, rfl, h2⟩ := peel h1
  obtain ⟨a2, xs, rfl, h3⟩ := peel h2
  obtain ⟨a3, xs, rfl, h4⟩ := peel h3
  obtain ⟨a4, xs, rfl, h5⟩ := peel h4
  obtain ⟨a5, xs, rfl, h6⟩ := peel h5
  obtain ⟨a6, xs, rfl, h7⟩ := peel h6
  obtain ⟨a7, xs, rfl, h8⟩ := peel h7
  obtain ⟨a8, xs, rfl, h9⟩ := peel h8
  have ht := checkArgsMatch_nil_iff.mp h9
  subst xs
  exact (exec5 a0 a1 a2 a3 a4 a5 a6 a7 a8).1.1

theorem safe6 : BodyVerified Captured.program 6 Captured.body_6
    (specs.safety Captured.body_6.identity) := by
  refine ⟨rfl,rfl,?_⟩
  intro xs h0 _
  change checkArgsMatch xs [.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false,.int .i8 false] = true at h0
  obtain ⟨a0, xs, rfl, h1⟩ := peel h0
  obtain ⟨a1, xs, rfl, h2⟩ := peel h1
  obtain ⟨a2, xs, rfl, h3⟩ := peel h2
  obtain ⟨a3, xs, rfl, h4⟩ := peel h3
  obtain ⟨a4, xs, rfl, h5⟩ := peel h4
  obtain ⟨a5, xs, rfl, h6⟩ := peel h5
  obtain ⟨a6, xs, rfl, h7⟩ := peel h6
  obtain ⟨a7, xs, rfl, h8⟩ := peel h7
  obtain ⟨a8, xs, rfl, h9⟩ := peel h8
  have ht := checkArgsMatch_nil_iff.mp h9
  subst xs
  exact (exec6 a0 a1 a2 a3 a4 a5 a6 a7 a8).1.1

theorem safe7 : BodyVerified Captured.program 7 Captured.body_7
    (specs.safety Captured.body_7.identity) := by
  refine ⟨rfl,rfl,?_⟩
  intro xs h0 _
  change checkArgsMatch xs [.int .i8 false,.int .i8 false] = true at h0
  obtain ⟨a0, xs, rfl, h1⟩ := peel h0
  obtain ⟨a1, xs, rfl, h2⟩ := peel h1
  have ht := checkArgsMatch_nil_iff.mp h2
  subst xs
  exact (exec7 a0 a1).1.1

theorem safe8 : BodyVerified Captured.program 8 Captured.body_8
    (specs.safety Captured.body_8.identity) := by
  refine ⟨rfl,rfl,?_⟩
  intro xs h0 _
  change checkArgsMatch xs [.int .i8 false,.int .i8 false] = true at h0
  obtain ⟨a0, xs, rfl, h1⟩ := peel h0
  obtain ⟨a1, xs, rfl, h2⟩ := peel h1
  have ht := checkArgsMatch_nil_iff.mp h2
  subst xs
  exact (exec8 a0 a1).1.1

theorem cardinalIff (c r d l u t : Byte) :
    cardinal c r d l u t = true ↔ passes c r d l u t := by
  simp only [cardinal, Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq, passes,
    Nat.max, Nat.min]
  omega

-- Positive contrast is monotone in the sample on the bright side and
-- antitone on the dark side. Move both minima through the contrast.
theorem brightMin (x y c : Nat) :
    Nat.min (gap x c) (gap y c) = gap (Nat.min x y) c := by
  dsimp only [Nat.min]
  unfold gap
  split <;> split <;> split <;> omega

theorem darkMin (x y c : Nat) :
    Nat.min (gap c x) (gap c y) = gap c (Nat.max x y) := by
  dsimp only [Nat.min,Nat.max]
  unfold gap
  split <;> split <;> split <;> omega

theorem maxBound (a b k : Nat) : max a b ≤ k ↔ a ≤ k ∧ b ≤ k := by omega

-- Every length-nine window has a horizontal and a vertical witness.

theorem diameters {c r d l u t q z : Byte} (miss : ¬ passes c r d l u t)
    (hor : q = r ∨ q = l) (vert : z = d ∨ z = u)
    {low high : Nat} (hq : low ≤ q.val ∧ q.val ≤ high) (hz : low ≤ z.val ∧ z.val ≤ high) :
    Nat.max (gap low c.val) (gap c.val high) ≤ t.val := by
  unfold passes at miss
  have m : (c.val + t.val < q.val ∧ c.val + t.val < z.val) ∨
      (q.val + t.val < c.val ∧ z.val + t.val < c.val) → False := by
    intro h
    apply miss
    simp only [Nat.max, Nat.min]
    cases hor <;> cases vert <;> subst q <;> subst z <;> omega
  dsimp only [Nat.max]
  rw [maxBound]
  constructor
  · apply Nat.le_of_not_gt
    intro h
    apply m
    left
    unfold gap at h
    split at h <;> omega
  · apply Nat.le_of_not_gt
    intro h
    apply m
    right
    unfold gap at h
    split at h <;> omega

theorem inside (p0 p1 p2 p3 p4 p5 p6 p7 p8 q : Byte)
    (h : q ∈ [p0,p1,p2,p3,p4,p5,p6,p7,p8]) :
    (Nat.min (Nat.min (Nat.min p0.val p1.val) (Nat.min p2.val p3.val)) (Nat.min (Nat.min p4.val p5.val) (Nat.min p6.val (Nat.min p7.val p8.val)))) ≤ q.val ∧
    q.val ≤ (Nat.max (Nat.max (Nat.max p0.val p1.val) (Nat.max p2.val p3.val)) (Nat.max (Nat.max p4.val p5.val) (Nat.max p6.val (Nat.max p7.val p8.val)))) := by
  have lo (a b k : Nat) : Nat.min a b ≤ k ↔ a ≤ k ∨ b ≤ k := by dsimp only [Nat.min]; omega
  have hi (a b k : Nat) : k ≤ Nat.max a b ↔ k ≤ a ∨ k ≤ b := by dsimp only [Nat.max]; omega
  simp at h
  rcases h with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> simp only [lo,hi] <;> omega

theorem sound (c p0 p1 p2 p3 p4 p5 p6 p7 p8 p9 p10 p11 p12 p13 p14 p15 t : Byte) (h : best c p0 p1 p2 p3 p4 p5 p6 p7 p8 p9 p10 p11 p12 p13 p14 p15 > t.val) :
    passes c p0 p4 p8 p12 t := by
  apply Classical.byContradiction
  intro miss
  apply Nat.not_le_of_gt h
  unfold best
  simp only [Nat.max, maxBound]
  simp only [strength, brightMin, darkMin]
  refine ⟨⟨⟨⟨?_, ?_⟩, ⟨?_, ?_⟩⟩, ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩⟩⟩, ⟨⟨⟨?_, ?_⟩, ⟨?_, ?_⟩⟩, ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩⟩⟩⟩
  · exact diameters (q := p0) (z := p4) miss (.inl rfl) (.inl rfl)
      (inside p0 p1 p2 p3 p4 p5 p6 p7 p8 _ (by simp)) (inside p0 p1 p2 p3 p4 p5 p6 p7 p8 _ (by simp))
  · exact diameters (q := p8) (z := p4) miss (.inr rfl) (.inl rfl)
      (inside p1 p2 p3 p4 p5 p6 p7 p8 p9 _ (by simp)) (inside p1 p2 p3 p4 p5 p6 p7 p8 p9 _ (by simp))
  · exact diameters (q := p8) (z := p4) miss (.inr rfl) (.inl rfl)
      (inside p2 p3 p4 p5 p6 p7 p8 p9 p10 _ (by simp)) (inside p2 p3 p4 p5 p6 p7 p8 p9 p10 _ (by simp))
  · exact diameters (q := p8) (z := p4) miss (.inr rfl) (.inl rfl)
      (inside p3 p4 p5 p6 p7 p8 p9 p10 p11 _ (by simp)) (inside p3 p4 p5 p6 p7 p8 p9 p10 p11 _ (by simp))
  · exact diameters (q := p8) (z := p4) miss (.inr rfl) (.inl rfl)
      (inside p4 p5 p6 p7 p8 p9 p10 p11 p12 _ (by simp)) (inside p4 p5 p6 p7 p8 p9 p10 p11 p12 _ (by simp))
  · exact diameters (q := p8) (z := p12) miss (.inr rfl) (.inr rfl)
      (inside p5 p6 p7 p8 p9 p10 p11 p12 p13 _ (by simp)) (inside p5 p6 p7 p8 p9 p10 p11 p12 p13 _ (by simp))
  · exact diameters (q := p8) (z := p12) miss (.inr rfl) (.inr rfl)
      (inside p6 p7 p8 p9 p10 p11 p12 p13 p14 _ (by simp)) (inside p6 p7 p8 p9 p10 p11 p12 p13 p14 _ (by simp))
  · exact diameters (q := p8) (z := p12) miss (.inr rfl) (.inr rfl)
      (inside p7 p8 p9 p10 p11 p12 p13 p14 p15 _ (by simp)) (inside p7 p8 p9 p10 p11 p12 p13 p14 p15 _ (by simp))
  · exact diameters (q := p0) (z := p12) miss (.inl rfl) (.inr rfl)
      (inside p8 p9 p10 p11 p12 p13 p14 p15 p0 _ (by simp)) (inside p8 p9 p10 p11 p12 p13 p14 p15 p0 _ (by simp))
  · exact diameters (q := p0) (z := p12) miss (.inl rfl) (.inr rfl)
      (inside p9 p10 p11 p12 p13 p14 p15 p0 p1 _ (by simp)) (inside p9 p10 p11 p12 p13 p14 p15 p0 p1 _ (by simp))
  · exact diameters (q := p0) (z := p12) miss (.inl rfl) (.inr rfl)
      (inside p10 p11 p12 p13 p14 p15 p0 p1 p2 _ (by simp)) (inside p10 p11 p12 p13 p14 p15 p0 p1 p2 _ (by simp))
  · exact diameters (q := p0) (z := p12) miss (.inl rfl) (.inr rfl)
      (inside p11 p12 p13 p14 p15 p0 p1 p2 p3 _ (by simp)) (inside p11 p12 p13 p14 p15 p0 p1 p2 p3 _ (by simp))
  · exact diameters (q := p0) (z := p4) miss (.inl rfl) (.inl rfl)
      (inside p12 p13 p14 p15 p0 p1 p2 p3 p4 _ (by simp)) (inside p12 p13 p14 p15 p0 p1 p2 p3 p4 _ (by simp))
  · exact diameters (q := p0) (z := p4) miss (.inl rfl) (.inl rfl)
      (inside p13 p14 p15 p0 p1 p2 p3 p4 p5 _ (by simp)) (inside p13 p14 p15 p0 p1 p2 p3 p4 p5 _ (by simp))
  · exact diameters (q := p0) (z := p4) miss (.inl rfl) (.inl rfl)
      (inside p14 p15 p0 p1 p2 p3 p4 p5 p6 _ (by simp)) (inside p14 p15 p0 p1 p2 p3 p4 p5 p6 _ (by simp))
  · exact diameters (q := p0) (z := p4) miss (.inl rfl) (.inl rfl)
      (inside p15 p0 p1 p2 p3 p4 p5 p6 p7 _ (by simp)) (inside p15 p0 p1 p2 p3 p4 p5 p6 p7 _ (by simp))

theorem threshold (m t : Byte) :
    (above m t).val = (if m.val > t.val then m.val else 0) ∧
    ((above m t).val = 0 ↔ m.val ≤ t.val) := by
  unfold above
  split <;> simp_all <;> omega

theorem result : contract Captured.program := by
  constructor
  · intro c r d l u t
    exact ⟨_,exec0 c r d l u t,cardinalIff c r d l u t⟩
  · intro c p0 p1 p2 p3 p4 p5 p6 p7 p8 p9 p10 p11 p12 p13 p14 p15 t
    let m := (top (top (quarter c p0 p1 p2 p3 p4 p5 p6 p7 p8 p9 p10 p11) (quarter c p4 p5 p6 p7 p8 p9 p10 p11 p12 p13 p14 p15)) (top (quarter c p8 p9 p10 p11 p12 p13 p14 p15 p0 p1 p2 p3) (quarter c p12 p13 p14 p15 p0 p1 p2 p3 p4 p5 p6 p7)))
    have eq : m.val = best c p0 p1 p2 p3 p4 p5 p6 p7 p8 p9 p10 p11 p12 p13 p14 p15 := by
      simp only [best, strength, brightMin, darkMin] <;> rfl
    have ht := threshold m t
    rw [eq] at ht
    refine ⟨above m t, exec1 c p0 p1 p2 p3 p4 p5 p6 p7 p8 p9 p10 p11 p12 p13 p14 p15 t,ht.1,ht.2,?_⟩
    intro h
    have ok := (cardinalIff c p0 p4 p8 p12 t).mpr (sound c p0 p1 p2 p3 p4 p5 p6 p7 p8 p9 p10 p11 p12 p13 p14 p15 t h)
    have r := exec0 c p0 p4 p8 p12 t
    rw [ok] at r
    exact r

public theorem verify : Expected.claim := by
  refine ⟨rfl,rfl,rfl,rfl,rfl,rfl,?_,result⟩
  have all : BodiesVerified Captured.program specs 0 Captured.program.bodies :=
    ⟨safe0,safe1,safe2,safe3,safe4,safe5,safe6,safe7,safe8,True.intro⟩
  intro i b hb
  have h := bodiesVerified_getElem all i b hb
  rw [Nat.zero_add] at h
  exact h
end Proof
end
