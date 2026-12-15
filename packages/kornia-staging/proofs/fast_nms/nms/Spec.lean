module
prelude
public import Trusted.MirSemantics
public import Init.Data.Nat.Basic
public import Init.Data.List.Basic

@[expose] public section
namespace Spec
open Trusted.MirAst Trusted.MirSemantics

noncomputable def returns (p : Program) (i : Nat) (args : List Val) (v : Val) : Prop :=
  let e := entryProgForBody p i
  let q : Query := { args := args }
  let out := TerminalOut.returned ⟨v, ⟨[]⟩⟩
  SatisfiesPost e q (fun o => o = out) ∧ ¬ Diverges e q ∧ Behavior e q out

def word (n : Nat) : Val := .scalar ⟨.i32, false, BitVec.ofNat 128 n⟩

def domain (_ : String) (args : List Val) : Prop :=
  (∃ ns : List Nat, ns.length = 9 ∧ (∀ n, List.Mem n ns → n < 4294967296) ∧ args = ns.map word) ∨
  (∃ c l r i u f, c < 4294967296 ∧ l < 4294967296 ∧ r < 4294967296 ∧ i < 16 ∧
    args = [word c, word l, word r, word i, .bool u, .bool f])

noncomputable def contract (p : Program) : Prop :=
  (∀ c a b d e f g h j : Fin 4294967296,
    let ns := [a.val,b.val,d.val,e.val,f.val,g.val,h.val,j.val]
    ∃ keep : Bool, returns p 0 (word c.val :: ns.map word) (.bool keep) ∧
      (keep = true ↔ c.val > 0 ∧ ∀ n, List.Mem n ns → c.val > n) ∧
      (keep = true ↔ c.val > ns.foldl Nat.max 0)) ∧
  (∀ c l r : Fin 4294967296, ∀ i : Fin 16, ∀ u f : Bool,
    let rival := Nat.max (if i.val = 0 then 0 else l.val) (if i.val = 15 then 0 else r.val)
    returns p 1 [word c.val, word l.val, word r.val, word i.val, .bool u, .bool f]
      (word (if u && f then (if rival < c.val then c.val else 0) else c.val)))

noncomputable def specs : Specs := ⟨domain, contract⟩
end Spec
end
