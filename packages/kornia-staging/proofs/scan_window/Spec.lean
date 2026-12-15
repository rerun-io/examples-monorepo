module
prelude
public import Trusted.MirSemantics
public import Init.Data.Nat.MinMax

@[expose] public section
namespace Spec
open Trusted.MirAst Trusted.MirSemantics

abbrev limit : Nat := 4294967296
def word (n : Nat) : Val := .scalar ⟨.i32, false, BitVec.ofNat 128 n⟩

-- Require a normal result and exclude divergent or alternate outcomes.
noncomputable def Returns (p : Program) (i : Nat) (args : List Val) (v : Val) : Prop :=
  let entry := entryProgForBody p i
  let q : Query := { args }
  let out := TerminalOut.returned ⟨v, ⟨[]⟩⟩
  SatisfiesPost entry q (fun o => o = out) ∧ ¬ Diverges entry q ∧ Behavior entry q out

def Chunk (cells k : Nat) : Prop :=
  1 ≤ k ∧ k ≤ 16 ∧ cells ≤ 64*k ∧ 64*(k-1) < cells

noncomputable def Scan (p : Program) : Prop :=
  ∀ cells : Nat, 1 ≤ cells → cells ≤ 1024 →
    ∃ (k : Nat) (lo hi : Nat → Nat), Returns p 0 [word cells] (word k) ∧ Chunk cells k ∧
      (∀ u, u < 64 →
        Returns p 1 [word u, word k] (word (lo u)) ∧
        Returns p 2 [word (lo u), word k, word cells] (word (hi u)) ∧
        lo u = u*k ∧ lo u + k ≤ 1024 ∧ hi u = min (lo u + k) cells ∧
        hi u ≤ cells ∧ (u = 63 → hi u = cells)) ∧
      (∀ r, r < cells → ∃ owner, owner < 64 ∧
        ∀ u, u < 64 → (lo u ≤ r ∧ r < hi u ↔ u = owner))

noncomputable def Layout (p : Program) : Prop :=
  ∀ rows cols : Nat, 1 ≤ rows → 1 ≤ cols → rows*cols ≤ 1024 →
    ∃ f : Nat → Nat,
      (∀ r, r < rows*cols →
        Returns p 3 [word r, word rows, word cols] (word (f r)) ∧
        f r = (r%rows)*cols + r/rows ∧ f r < rows*cols ∧
        (f r%cols)*rows + f r/cols = r) ∧
      (∀ a b, a < rows*cols → b < rows*cols → a ≠ b → f a ≠ f b)

noncomputable def Buffers (p : Program) : Prop :=
  (∀ s u, s < 6 → u < 64 →
    ∃ a b, Returns p 4 [word s, word u] (word a) ∧
      Returns p 5 [word s, word u] (word b) ∧
      a = s%2*64 + u ∧ b = (1-s%2)*64 + u ∧
      a < 128 ∧ b < 128 ∧ a/64 ≠ b/64 ∧ (s = 5 → b = u) ∧
      (∀ offset v, offset ≤ u → v < 64 → offset ≤ a ∧
        (a-offset)/64 ≠ ((1-s%2)*64+v)/64)) ∧
  (∀ a budget cells, a < budget → budget < limit → a < cells → cells ≤ 1024 →
    ∃ x, Returns p 6 [word a, word budget, word cells] (word x) ∧
      x = 1 + a*2 ∧ x < 1 + cells*2 ∧ x+1 < 1 + cells*2)

noncomputable def Pyramid (p : Program) : Prop :=
  ∀ c x : Nat, 1 ≤ c → x ≤ 65536 → 2*c+14 ≤ x →
    ∃ load store, Returns p 7 [word c] (word load) ∧ Returns p 8 [word c] (word store) ∧
      load = 2*c+6+8 ∧ store = c+4 ∧ load ≤ x ∧ store ≤ x/2 ∧
      (∀ i, i < 8 → 2*c+6+i < x) ∧ (∀ i, i < 4 → c+i < x/2)

noncomputable def Window (p : Program) : Prop :=
  (∀ off size, off + size < limit →
    ∃ stop, Returns p 9 [word off, word size] (word stop) ∧
      stop = off + size ∧ stop < limit ∧ (∀ i, i < size → off ≤ off+i ∧ off+i < stop)) ∧
  (∀ a b c d e : Nat,
    let total := 6*(a+b) + 15*(c+d+e)
    let split := 6*(a+d) + 15*c + 6*b + 9*d + 15*e
    split = total ∧ (total < limit →
      Returns p 10 [word a, word b, word c, word d, word e] (word split)))

noncomputable def specs : Specs :=
  ⟨fun _ _ => True, fun p => Scan p ∧ Layout p ∧ Buffers p ∧ Pyramid p ∧ Window p⟩
end Spec
end
