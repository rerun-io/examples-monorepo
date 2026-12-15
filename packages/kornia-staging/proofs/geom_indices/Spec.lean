module
prelude
public import Trusted.MirSemantics
public import Init.Data.Nat.MinMax

@[expose] public section
namespace Spec
open Trusted.MirAst Trusted.MirSemantics

abbrev limit : Nat := 18446744073709551616
def word (n : Nat) : Val := .scalar ⟨.isize, false, BitVec.ofNat 128 n⟩

-- Require a normal result and exclude divergent or alternate outcomes.
noncomputable def Returns (p : Program) (i : Nat) (args : List Val) (v : Val) : Prop :=
  let entry := entryProgForBody p i
  let q : Query := { args }
  let out := TerminalOut.returned ⟨v, ⟨[]⟩⟩
  SatisfiesPost entry q (fun o => o = out) ∧ ¬ Diverges entry q ∧ Behavior entry q out

def Grid (w c : Nat) : Prop := 0 < c ∧ c ≤ w

def Packed (slot size : Nat) : Prop :=
  slot < size ∧ slot < max 128 ((size + 3) / 4) * 4

-- A strip owns [y0,y1) and reads one extra row on each available side.
-- Include the horizontal filter's extra reads as well as the NMS centre.
def Strips (c step rows : Nat) : Prop :=
  let side := c - 6
  0 < step ∧ step ≤ side ∧
  ∀ i, i < (side + step - 1) / step →
    let y0 := i * step
    let y1 := min (y0 + step) side
    let sy0 := if y0 = 0 then 0 else y0 - 1
    let sy1 := min (y1 + 1) side
    sy0 ≤ y0 ∧ y0 < y1 ∧ y1 ≤ sy1 ∧ sy1 - sy0 ≤ rows ∧
    ∀ halo, halo ≤ 1 →
      let w := side + 2 * halo
      (∀ x y dx dy, x < side → y0 ≤ y → y < y1 → dx ≤ 2 → dy ≤ 2 →
        0 < x + dx → x + dx ≤ side → 0 < y + dy → y + dy ≤ side →
        let ly := y - sy0
        let nx := x + dx - 1 + halo
        1 ≤ ly + dy ∧ halo ≤ nx ∧ nx + halo < w ∧
        ∀ col, nx ≤ col + halo → col ≤ nx + halo →
          Packed ((ly + dy - 1) * w + col) (rows * w)) ∧
      (∀ x y dx dy, x < w → y < side → dx ≤ 6 → dy ≤ 6 →
        Packed ((y + dy) * (c + 2 * halo) + x + dx) (c * (c + 2 * halo)))

def Mirror (x h r : Nat) : Prop :=
  r < h ∧ (x < h → r = x) ∧ (h ≤ x → r + x + 2 = 2 * h)

def Fits (w h levels : Nat) : Prop :=
  ∀ i, i < levels → 3 ≤ w / 2^i ∧ 3 ≤ h / 2^i

noncomputable def geometry (p : Program) : Prop :=
  (∀ w c, w < limit → Grid w c →
    ∃ n, Returns p 0 [word w, word c] (word n) ∧
      0 < n ∧ n * c ≤ w ∧ w < (n+1) * c) ∧
  (∀ w c, w < limit → Grid w c →
    ∃ start, Returns p 1 [word w, word c] (word start) ∧
      2 * start ≤ w % c ∧ w % c ≤ 2 * start + 1) ∧
  (∀ w c col x, w < limit → Grid w c → col < w / c → x < c →
    Returns p 2 [word w, word c, word col, word x] (.bool true) ∧
      w % c / 2 + col * c + x < w) ∧
  (∀ c, 8 ≤ c → c ≤ 128 →
    ∃ step rows, Returns p 5 [word c] (word step) ∧ Returns p 3 [word c] (word rows) ∧
      (c ≤ 48 → step = c - 6 ∧ rows = step) ∧
      (48 < c → c - 6 ≤ 2 * step ∧ 2 * step ≤ c - 5 ∧ rows = step + 1) ∧
      Strips c step rows) ∧
  (∀ y w x rows, y < rows → x < w → rows * w < limit →
    ∃ slot, Returns p 4 [word y, word w, word x] (word slot) ∧
      slot = y * w + x ∧ Packed slot (rows * w)) ∧
  (∀ cap s, cap < limit → s < limit →
    ∃ b, Returns p 6 [word cap, word s] (word b) ∧ b ≤ cap ∧
      (cap ≤ s → b = 0) ∧ (s ≤ cap → s + b = cap) ∧
      (cap < s → ¬ ∃ d : Nat, s + d = cap)) ∧
  (∀ w h l, w < limit → h < limit → l < limit →
    ∃ b, Returns p 7 [word w, word h, word l] (.bool b) ∧ (b = true ↔ Fits w h l)) ∧
  (∀ d, d < limit →
    ∃ n, Returns p 8 [word d] (word n) ∧ n ≤ d ∧ 2*n ≤ d ∧ d ≤ 2*n+1) ∧
  (∀ raw h, raw < limit → h < limit → 3 ≤ h → raw ≤ 2*(h/2)+2 →
    ∃ r, Returns p 9 [word raw, word h] (word r) ∧ Mirror (raw - 2 + (2 - raw)) h r) ∧
  (∀ x h, x < limit → h < limit → 3 ≤ h → x+2 ≤ 2*h →
    ∃ r, Returns p 10 [word x, word h] (word r) ∧ Mirror x h r) ∧
  (∀ x k, x < limit → k < limit →
    ∃ r, Returns p 11 [word x, word k] (word r) ∧ r + min x k = max x k) ∧
  (∀ i c, i < limit → c < limit → 0 < c →
    ∃ n, Returns p 12 [word i, word c] (word n) ∧ n < c ∧
      (i+1 < c → n = i+1) ∧ (c ≤ i+1 → n = 0)) ∧
  (∀ cols rows px py : Nat, cols * rows ≤ 1024 → px < cols → py < rows →
    py * cols + px < 1024)

-- Safe Profile v1 roots admit all typed inputs. Functional domains above
-- constrain only the extra results, never the mandatory BodyVerified checks.
noncomputable def specs : Specs := ⟨fun _ _ => True, geometry⟩
end Spec
end
