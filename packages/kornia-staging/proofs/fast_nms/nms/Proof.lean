module
prelude
public import Init.ByCases
public import Support
public import Expected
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

def x (i : Nat) : SymScalar := .var i .i32 false
def gt (j : Nat) : SymBool := .cmp .gt (x 0) (x j)
def both (a b : SymBool) : SymBool := .bin .bitAnd a b
def either (a b : SymBool) : SymBool := .bin .bitOr a b
def strict := (both (both (both (both (both (both (both (gt 1) (gt 2)) (gt 3)) (gt 4)) (gt 5)) (gt 6)) (gt 7)) (gt 8))
def edge (n : Nat) : SymBool := .cmp .eq (x 3) (.lit ⟨.i32,false,BitVec.ofNat 128 n⟩)
def keep := either (.not (both (.var 4) (.var 5)))
  (both (either (edge 0) (gt 1)) (either (edge 15) (gt 2)))
def laneArgs : List SymVal :=
  [.scalar (x 0),.scalar (x 1),.scalar (x 2),.scalar (x 3),.bool (.var 4),.bool (.var 5)]
def laneTree : SymPathTree :=
  .splitBool keep (.ret (.conc (word 0)) []) (.ret (.scalar (x 0)) [])
def nine : List SymVal := [.scalar (x 0),.scalar (x 1),.scalar (x 2),.scalar (x 3),.scalar (x 4),.scalar (x 5),.scalar (x 6),.scalar (x 7),.scalar (x 8)]

theorem strictRun : symProgExecTree (entryProgForBody Captured.program 0) [] 100
    (symProgEntry 0 Captured.body_0 nine) = some (.ret (.bool strict) []) := rfl

theorem laneRun : symProgExecTree (entryProgForBody Captured.program 1) [] 70
    (symProgEntry 1 Captured.body_1 laneArgs) = some laneTree := rfl
def sv (n : Nat) : ScalarVal := ⟨.i32, false, BitVec.ofNat 128 n⟩

theorem natEq {n : Nat} (h : n < 4294967296) :
    (BitVec.ofNat 128 n).toNat = n := Nat.mod_eq_of_lt (by omega)

theorem small {n : Nat} (h : n < 4294967296) :
    (BitVec.ofNat 128 n).toNat < intWidthModulus .i32 := by rw [natEq h]; exact h

theorem input {e : SymEnv} {i n : Nat} (he : e i = word n) (h : n < 4294967296) :
    (x i).eval e = sv n := by
  simp only [x, SymScalar.eval, he, word, truncateBitsComp_eq, truncateBits_of_toNat_lt (small h), sv]
theorem good {n : Nat} (h : n < 4294967296) :
    checkVal (word n) (.int .i32 false) = true :=
  checkVal_scalar_of_toNat_lt (small h)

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

abbrev W := Fin 4294967296

theorem strictTotal (c a b d e f g h j : W) :
    returns Captured.program 0 [word c.val,word a.val,word b.val,word d.val,word e.val,word f.val,word g.val,word h.val,word j.val]
      (.bool (decide (c.val > a.val) && decide (c.val > b.val) && decide (c.val > d.val) && decide (c.val > e.val) && decide (c.val > f.val) && decide (c.val > g.val) && decide (c.val > h.val) && decide (c.val > j.val))) := by
  let E : SymEnv := fun k => match k with
    | 0 => word c.val
    | 1 => word a.val
    | 2 => word b.val
    | 3 => word d.val
    | 4 => word e.val
    | 5 => word f.val
    | 6 => word g.val
    | 7 => word h.val
    | 8 => word j.val
    | _ => .unit
  have h0 := input (e := E) (i := 0) rfl c.isLt
  have h1 := input (e := E) (i := 1) rfl a.isLt
  have h2 := input (e := E) (i := 2) rfl b.isLt
  have h3 := input (e := E) (i := 3) rfl d.isLt
  have h4 := input (e := E) (i := 4) rfl e.isLt
  have h5 := input (e := E) (i := 5) rfl f.isLt
  have h6 := input (e := E) (i := 6) rfl g.isLt
  have h7 := input (e := E) (i := 7) rfl h.isLt
  have h8 := input (e := E) (i := 8) rfl j.isLt
  refine total rfl rfl strictRun E ?_ ?_ ?_
  · change [Val.scalar ((x 0).eval E),Val.scalar ((x 1).eval E),Val.scalar ((x 2).eval E),Val.scalar ((x 3).eval E),Val.scalar ((x 4).eval E),Val.scalar ((x 5).eval E),Val.scalar ((x 6).eval E),Val.scalar ((x 7).eval E),Val.scalar ((x 8).eval E)] = _
    rw [h0,h1,h2,h3,h4,h5,h6,h7,h8]
    rfl
  · change checkArgsMatch [word c.val,word a.val,word b.val,word d.val,word e.val,word f.val,word g.val,word h.val,word j.val] [.int .i32 false,.int .i32 false,.int .i32 false,.int .i32 false,.int .i32 false,.int .i32 false,.int .i32 false,.int .i32 false,.int .i32 false] = true
    simp only [checkArgsMatch, good c.isLt,good a.isLt,good b.isLt,good d.isLt,good e.isLt,good f.isLt,good g.isLt,good h.isLt,good j.isLt, Bool.true_and] <;> rfl
  · refine ⟨rfl,?_⟩
    change Val.bool (strict.eval E) = _
    simp only [strict,both,band,gt,evgt h0 h1 c.isLt a.isLt,evgt h0 h2 c.isLt b.isLt,evgt h0 h3 c.isLt d.isLt,evgt h0 h4 c.isLt e.isLt,evgt h0 h5 c.isLt f.isLt,evgt h0 h6 c.isLt g.isLt,evgt h0 h7 c.isLt h.isLt,evgt h0 h8 c.isLt j.isLt]

theorem edgeEval {E : SymEnv} {i n : Nat} (h : (x 3).eval E = sv i)
    (hi : i < 4294967296) (hn : n < 4294967296) :
    (edge n).eval E = decide (i = n) := by
  have hh : evalBinOp .eq (word i) (word n) = .ok (.bool (decide (i = n))) := by
    change Except.ok (Val.bool (decodeScalar (sv i) == decodeScalar (sv n))) = _
    unfold sv
    rw [decodeScalar_unsigned_of_lt (small hi), decodeScalar_unsigned_of_lt (small hn), natEq hi, natEq hn]
    apply congrArg Except.ok
    apply congrArg Val.bool
    apply Bool.eq_iff_iff.mpr
    simp <;> omega
  unfold word at hh
  unfold edge
  rw [SymBool.eval, h, SymScalar.eval, truncateBitsComp_eq, truncateBits_of_toNat_lt (small hn), evalBinOpComp_eq]
  unfold sv
  rw [hh]

def filtered (c l r i : Nat) (u f : Bool) :=
  if u && f then
    if Nat.max (if i = 0 then 0 else l) (if i = 15 then 0 else r) < c then c else 0
  else c

theorem laneDecision (c l r i : Nat) (u f : Bool) :
    (if (!(u && f) || (((decide (i = 0)) || decide (c > l)) &&
       (decide (i = 15) || decide (c > r)))) then c else 0) = filtered c l r i u f := by
  unfold filtered
  cases h : u && f <;> simp [Nat.max]
  by_cases z : i = 0 <;> by_cases t : i = 15 <;> simp [z,t] <;> split <;> split <;> omega

theorem laneTotal (c l r i : W) (u f : Bool) :
    returns Captured.program 1 [word c.val, word l.val, word r.val, word i.val, .bool u, .bool f]
      (word (filtered c.val l.val r.val i.val u f)) := by
  let E : SymEnv := fun k => match k with
    | 0 => word c.val
    | 1 => word l.val
    | 2 => word r.val
    | 3 => word i.val
    | 4 => .bool u
    | 5 => .bool f
    | _ => .unit
  have h0 := input (e := E) (i := 0) rfl c.isLt
  have h1 := input (e := E) (i := 1) rfl l.isLt
  have h2 := input (e := E) (i := 2) rfl r.isLt
  have h3 := input (e := E) (i := 3) rfl i.isLt
  refine total rfl rfl laneRun E ?_ ?_ ?_
  · change [Val.scalar ((x 0).eval E),Val.scalar ((x 1).eval E),Val.scalar ((x 2).eval E),Val.scalar ((x 3).eval E),Val.bool u,Val.bool f] = _
    rw [h0,h1,h2,h3]
    rfl
  · change checkArgsMatch [word c.val,word l.val,word r.val,word i.val,.bool u,.bool f] [.int .i32 false,.int .i32 false,.int .i32 false,.int .i32 false,.bool,.bool] = true
    simp only [checkArgsMatch, good c.isLt,good l.isLt,good r.isLt,good i.isLt, Bool.true_and] <;> rfl
  · have hk : keep.eval E =
        (!(u && f) || (((decide (i.val = 0)) || decide (c.val > l.val)) &&
          (decide (i.val = 15) || decide (c.val > r.val)))) := by
      simp only [keep, both, either, bor, band, gt, evgt h0 h1 c.isLt l.isLt, evgt h0 h2 c.isLt r.isLt,
        edgeEval h3 i.isLt (n := 0) (by decide), edgeEval h3 i.isLt (n := 15) (by decide)]
      rfl
    constructor
    · intro h
      refine ⟨rfl,?_⟩
      rw [hk] at h
      change word 0 = _
      apply congrArg word
      rw [← laneDecision, h]
      rfl
    · intro h
      refine ⟨rfl,?_⟩
      rw [hk] at h
      change Val.scalar ((x 0).eval E) = _
      rw [h0]
      change word c.val = _
      apply congrArg word
      rw [← laneDecision, h]
      rfl


theorem safe0 : BodyVerified Captured.program 0 Captured.body_0
    (specs.safety Captured.body_0.identity) := by
  refine ⟨rfl,rfl,?_⟩
  intro xs h0 _
  change checkArgsMatch xs [.int .i32 false,.int .i32 false,.int .i32 false,.int .i32 false,.int .i32 false,.int .i32 false,.int .i32 false,.int .i32 false,.int .i32 false] = true at h0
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
  exact (strictTotal a0 a1 a2 a3 a4 a5 a6 a7 a8).1.1

theorem safe1 : BodyVerified Captured.program 1 Captured.body_1
    (specs.safety Captured.body_1.identity) := by
  refine ⟨rfl,rfl,?_⟩
  intro xs h0 _
  change checkArgsMatch xs [.int .i32 false,.int .i32 false,.int .i32 false,.int .i32 false,.bool,.bool] = true at h0
  obtain ⟨a0, xs, rfl, h1⟩ := peel h0
  obtain ⟨a1, xs, rfl, h2⟩ := peel h1
  obtain ⟨a2, xs, rfl, h3⟩ := peel h2
  obtain ⟨a3, xs, rfl, h4⟩ := peel h3
  obtain ⟨v, xs, rfl, hv, h5⟩ := checkArgsMatch_cons_iff.mp h4
  obtain ⟨b0, rfl⟩ := checkVal_bool_iff.mp hv
  obtain ⟨v, xs, rfl, hv, h6⟩ := checkArgsMatch_cons_iff.mp h5
  obtain ⟨b1, rfl⟩ := checkVal_bool_iff.mp hv
  have ht := checkArgsMatch_nil_iff.mp h6
  subst xs
  exact (laneTotal a0 a1 a2 a3 b0 b1).1.1
theorem result : contract Captured.program := by
  constructor
  · intro c a b d e f g h j
    refine ⟨_, strictTotal c a b d e f g h j, ?_, ?_⟩
    · simp only [Bool.and_eq_true, decide_eq_true_eq]
      constructor
      · intro hh
        refine ⟨by omega, ?_⟩
        intro n hn
        change n ∈ [a.val,b.val,d.val,e.val,f.val,g.val,h.val,j.val] at hn
        simp at hn
        omega
      · intro hh
        have hn := hh.2
        have ha := hn a.val (by change a.val ∈ [a.val,b.val,d.val,e.val,f.val,g.val,h.val,j.val]; simp)
        have hb := hn b.val (by change b.val ∈ [a.val,b.val,d.val,e.val,f.val,g.val,h.val,j.val]; simp)
        have hd := hn d.val (by change d.val ∈ [a.val,b.val,d.val,e.val,f.val,g.val,h.val,j.val]; simp)
        have he := hn e.val (by change e.val ∈ [a.val,b.val,d.val,e.val,f.val,g.val,h.val,j.val]; simp)
        have hf := hn f.val (by change f.val ∈ [a.val,b.val,d.val,e.val,f.val,g.val,h.val,j.val]; simp)
        have hg := hn g.val (by change g.val ∈ [a.val,b.val,d.val,e.val,f.val,g.val,h.val,j.val]; simp)
        have hh := hn h.val (by change h.val ∈ [a.val,b.val,d.val,e.val,f.val,g.val,h.val,j.val]; simp)
        have hj := hn j.val (by change j.val ∈ [a.val,b.val,d.val,e.val,f.val,g.val,h.val,j.val]; simp)
        omega
    · simp [List.foldl] <;> omega
  · intro c l r i u f
    exact laneTotal c l r ⟨i.val,by omega⟩ u f

public theorem verify : Expected.claim := by
  refine ⟨rfl,rfl,rfl,rfl,rfl,rfl,?_,result⟩
  have all : BodiesVerified Captured.program specs 0 Captured.program.bodies :=
    ⟨safe0,safe1,True.intro⟩
  intro i b hb
  have h := bodiesVerified_getElem all i b hb
  rw [Nat.zero_add] at h
  exact h
end Proof
end
