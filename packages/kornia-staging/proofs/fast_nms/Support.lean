module
prelude
public import Expected
public import Anneal.MirSymExec.SymTree
public import Init.Omega
public import Init.Data.BitVec.Lemmas
public import Init.Data.List.Lemmas
set_option maxHeartbeats 1500000
set_option maxRecDepth 8192

@[expose] public section
namespace Scalar
open Trusted.MirAst Trusted.MirSemantics Anneal.MirWp Anneal.MirSymExec Anneal.MirTotal
open Anneal.MirSymExecCall Anneal.MirSymExec.SymTree Spec

theorem total {i fuel : Nat} {b : Body} {a : List SymVal} {cuts : List SymCallCut}
    {t : SymPathTree} {vs : List Val} {out : Val}
    (hb : Trusted.MirSemantics.getElem? Captured.program.bodies i = some b)
    (ha : BodyStaticAdmitted Captured.program b = true)
    (ht : symProgExecTree (entryProgForBody Captured.program i) cuts fuel
      (symProgEntry i b a) = some t)
    (e : SymEnv) (hm : a.map (SymVal.eval e) = vs)
    (hv : ValidEntryArgs b vs)
    (hp : SymTreeHolds (entryProgForBody Captured.program i) e (fun v => v = out) t) :
    returns Captured.program i vs out := by
  subst vs
  obtain ⟨_, h, t, p⟩ := symProgExecTree_entry_eq_behavior hb ha e hv ht hp
  exact ⟨p _ rfl, t, h⟩

theorem peel {w : IntWidth} {tys : List MirTy} {xs : List Val}
    (h : checkArgsMatch xs (.int w false :: tys) = true) :
    ∃ (n : Fin (intWidthModulus w)) (tail : List Val),
      xs = Val.scalar ⟨w,false,BitVec.ofNat 128 n.val⟩ :: tail ∧
      checkArgsMatch tail tys = true := by
  obtain ⟨v, tail, rfl, hv, rest⟩ := checkArgsMatch_cons_iff.mp h
  obtain ⟨bits,rfl,he⟩ := checkVal_int_iff.mp hv
  have hl : bits.toNat < intWidthModulus w := by
    have eq := toNat_truncateBits w bits
    rw [he] at eq
    exact eq.symm ▸ (show Nat.mod bits.toNat (intWidthModulus w) < intWidthModulus w from
      Nat.mod_lt _ (by cases w <;> decide))
  refine ⟨⟨bits.toNat, hl⟩,tail,?_,rest⟩
  have hh : BitVec.ofNat 128 bits.toNat = bits := by
    apply bitVec_eq_of_toNat_eq
    exact Nat.mod_eq_of_lt bits.isLt
  change Val.scalar _ :: tail = Val.scalar ⟨w,false,BitVec.ofNat 128 bits.toNat⟩ :: tail
  rw [hh]

theorem band (e : SymEnv) (a b : SymBool) :
    (SymBool.bin .bitAnd a b).eval e = (a.eval e && b.eval e) := rfl
theorem bor (e : SymEnv) (a b : SymBool) :
    (SymBool.bin .bitOr a b).eval e = (a.eval e || b.eval e) := rfl

end Scalar
end
