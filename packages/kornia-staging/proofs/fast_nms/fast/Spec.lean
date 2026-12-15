module
prelude
public import Trusted.MirSemantics
public import Init.Data.Nat.Basic

@[expose] public section
namespace Spec
open Trusted.MirAst Trusted.MirSemantics

noncomputable def returns (p : Program) (i : Nat) (args : List Val) (v : Val) : Prop :=
  let e := entryProgForBody p i
  let q : Query := { args := args }
  let out := TerminalOut.returned ⟨v, ⟨[]⟩⟩
  SatisfiesPost e q (fun o => o = out) ∧ ¬ Diverges e q ∧ Behavior e q out

abbrev Byte := Fin 256
def byte (x : Byte) : Val := .scalar ⟨.i8, false, BitVec.ofNat 128 x.val⟩

-- Contrast is zero on the wrong side of the centre.
def gap (x y : Nat) := if y < x then x - y else 0

-- Take the weakest contrast in each polarity, with zero as the floor.
def strength (c p0 p1 p2 p3 p4 p5 p6 p7 p8 : Byte) : Nat :=
  Nat.max
    (Nat.min
      (Nat.min (Nat.min (gap p0.val c.val) (gap p1.val c.val)) (Nat.min (gap p2.val c.val) (gap p3.val c.val)))
      (Nat.min (Nat.min (gap p4.val c.val) (gap p5.val c.val)) (Nat.min (gap p6.val c.val) (Nat.min (gap p7.val c.val) (gap p8.val c.val)))))
    (Nat.min
      (Nat.min (Nat.min (gap c.val p0.val) (gap c.val p1.val)) (Nat.min (gap c.val p2.val) (gap c.val p3.val)))
      (Nat.min (Nat.min (gap c.val p4.val) (gap c.val p5.val)) (Nat.min (gap c.val p6.val) (Nat.min (gap c.val p7.val) (gap c.val p8.val)))))

-- Enumerate every length-nine window of the ring, including wraparound.
def best (c p0 p1 p2 p3 p4 p5 p6 p7 p8 p9 p10 p11 p12 p13 p14 p15 : Byte) : Nat :=
  (Nat.max (Nat.max (Nat.max (Nat.max
    (strength c p0 p1 p2 p3 p4 p5 p6 p7 p8)
    (strength c p1 p2 p3 p4 p5 p6 p7 p8 p9)) (Nat.max
    (strength c p2 p3 p4 p5 p6 p7 p8 p9 p10)
    (strength c p3 p4 p5 p6 p7 p8 p9 p10 p11))) (Nat.max (Nat.max
    (strength c p4 p5 p6 p7 p8 p9 p10 p11 p12)
    (strength c p5 p6 p7 p8 p9 p10 p11 p12 p13)) (Nat.max
    (strength c p6 p7 p8 p9 p10 p11 p12 p13 p14)
    (strength c p7 p8 p9 p10 p11 p12 p13 p14 p15)))) (Nat.max (Nat.max (Nat.max
    (strength c p8 p9 p10 p11 p12 p13 p14 p15 p0)
    (strength c p9 p10 p11 p12 p13 p14 p15 p0 p1)) (Nat.max
    (strength c p10 p11 p12 p13 p14 p15 p0 p1 p2)
    (strength c p11 p12 p13 p14 p15 p0 p1 p2 p3))) (Nat.max (Nat.max
    (strength c p12 p13 p14 p15 p0 p1 p2 p3 p4)
    (strength c p13 p14 p15 p0 p1 p2 p3 p4 p5)) (Nat.max
    (strength c p14 p15 p0 p1 p2 p3 p4 p5 p6)
    (strength c p15 p0 p1 p2 p3 p4 p5 p6 p7)))))

def passes (c r d l u t : Byte) : Prop :=
  (c.val + t.val < Nat.max r.val l.val ∧ c.val + t.val < Nat.max d.val u.val) ∨
  (Nat.min r.val l.val + t.val < c.val ∧ Nat.min d.val u.val + t.val < c.val)

def domain (_ : String) (args : List Val) : Prop :=
  ∃ xs : List Byte, 2 ≤ xs.length ∧ xs.length ≤ 18 ∧ args = xs.map byte

noncomputable def contract (p : Program) : Prop :=
  (∀ c r d l u t, ∃ b : Bool,
    returns p 0 ([c,r,d,l,u,t].map byte) (.bool b) ∧ (b = true ↔ passes c r d l u t)) ∧
  (∀ c p0 p1 p2 p3 p4 p5 p6 p7 p8 p9 p10 p11 p12 p13 p14 p15 t : Byte,
    let m := best c p0 p1 p2 p3 p4 p5 p6 p7 p8 p9 p10 p11 p12 p13 p14 p15
    ∃ v : Byte, returns p 1 ([c,p0,p1,p2,p3,p4,p5,p6,p7,p8,p9,p10,p11,p12,p13,p14,p15,t].map byte) (byte v) ∧
      v.val = (if m > t.val then m else 0) ∧ (v.val = 0 ↔ m ≤ t.val) ∧
      (m > t.val → returns p 0 ([c,p0,p4,p8,p12,t].map byte) (.bool true)))

noncomputable def specs : Specs := ⟨domain, contract⟩
end Spec
end
