module
prelude
public import Trusted.MirSemantics

@[expose] public section
namespace Spec
open Trusted.MirAst Trusted.MirSemantics

def word (x : Nat) : Val := .scalar ⟨.i32, false, BitVec.ofNat 128 x⟩

def valid (x y s : Nat) : Prop := x < 4096 ∧ y < 4096 ∧ 1 ≤ s ∧ s ≤ 255

def domain (name : String) (args : List Val) : Prop :=
  (name = "rust-path-v1::pack_cell_key" ∧ ∃ x y s, valid x y s ∧ args = [word x, word y, word s]) ∨
  (∃ k, k < 4294967296 ∧ args = [word k]) ∨
  (name = "rust-path-v1::two_tier_dominance" ∧ ∃ h l t, h ≤ 255 ∧ l ≤ 255 ∧ t ≤ 255 ∧ args = [word h, word l, word t])

noncomputable def returns (p : Program) (i : Nat) (args : List Val) (v : Val) : Prop :=
  let e := entryProgForBody p i
  let q : Query := { args := args }
  let out := TerminalOut.returned ⟨v, ⟨[]⟩⟩
  SatisfiesPost e q (fun o => o = out) ∧ ¬ Diverges e q ∧ Behavior e q out

noncomputable def contract (p : Program) : Prop :=
  ∃ key : Nat → Nat → Nat → Nat,
    (∀ x y s, valid x y s →
      returns p 0 [word x, word y, word s] (word (key x y s)) ∧
      key x y s < 4294967295 ∧
      returns p 1 [word (key x y s)] (word x) ∧
      returns p 2 [word (key x y s)] (word y) ∧
      returns p 3 [word (key x y s)] (word s)) ∧
    (∀ x y s a b t, valid x y s → valid a b t →
      (key x y s < key a b t ↔ s > t ∨ (s = t ∧ (y < b ∨ (y = b ∧ x < a))))) ∧
    (∀ h l t, h ≤ 255 → l ≤ 255 → t ≤ 255 →
      returns p 4 [word h, word l, word t] (.bool (decide (h > t) && decide (l ≤ t))) ∧
      (h > t → l ≤ t → ∀ x y a b, valid x y h → valid a b l → key x y h < key a b l))

noncomputable def specs : Specs := ⟨domain, contract⟩
end Spec
end
