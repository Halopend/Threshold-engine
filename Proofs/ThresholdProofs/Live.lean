import ThresholdProofs.StepForm
import Mathlib.Analysis.Convex.SpecificFunctions.Deriv

/-!
# The rest of the app's transforms

What the falloffs, the shells, the powers, the ring and the turn through the fourth dimension need beyond
the laws that were here.
-/

namespace Threshold
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
local notation "⟪" x ", " y "⟫" => @inner ℝ E _ x y

/-- LAW `falloff`. A map that does nothing within `gap` and stretches by at most `M` anywhere grows a ball no
faster than a radial fold of factor 1 at radius `M·gap / (M - 1)`, whose innermost point is known. -/
theorem falloff_carried {M gap ρ g : ℝ} (hM : 1 < M) (hgap : 0 < gap) (hρ : 0 ≤ ρ)
    (hr : ρ < M * gap / (M - 1)) (near : ρ ≤ gap → g ≤ ρ) (far : g ≤ M * ρ) :
    g ≤ M * gap / (M - 1) / (M * gap / (M - 1) - ρ) * ρ := by
  have hM' : 0 < M - 1 := by linarith
  set r := M * gap / (M - 1) with hrdef
  have hd : 0 < r - ρ := sub_pos.2 hr
  have hrM : r * (M - 1) = M * gap := by rw [hrdef]; field_simp
  rcases le_total ρ gap with h | h
  · refine (near h).trans ?_
    have : 1 ≤ r / (r - ρ) := by rw [le_div_iff₀ hd]; linarith
    nlinarith
  · refine far.trans (mul_le_mul_of_nonneg_right ?_ hρ)
    rw [le_div_iff₀ hd]
    nlinarith

/-- LAW `radial_shift`. Moving points in or out by an amount that changes at most `L` per unit, and is
nothing in the middle, stretches by at most `1 + L`. -/
theorem radial_shift_le {D : ℝ → ℝ} {L : ℝ} (hL : 0 ≤ L) (h₀ : D 0 = 0)
    (hD : ∀ r s, 0 ≤ r → 0 ≤ s → |D r - D s| ≤ L * |r - s|) (x y : E) :
    ‖(max (‖x‖ + D ‖x‖) 0 / ‖x‖) • x - (max (‖y‖ + D ‖y‖) 0 / ‖y‖) • y‖ ≤ (1 + L) * ‖x - y‖ := by
  have hb : ∀ z : E, 0 ≤ max (‖z‖ + D ‖z‖) 0 / ‖z‖ ∧ max (‖z‖ + D ‖z‖) 0 / ‖z‖ ≤ 1 + L := fun z => by
    refine ⟨by positivity, ?_⟩
    rcases eq_or_lt_of_le (norm_nonneg z) with h | h
    · rw [← h]; simp; linarith
    · rw [div_le_iff₀ h]
      have := hD ‖z‖ 0 h.le le_rfl
      rw [h₀, sub_zero, sub_zero, abs_of_pos h] at this
      exact max_le (by nlinarith [le_abs_self (D ‖z‖)]) (by positivity)
  have hm : ∀ z : E, max (‖z‖ + D ‖z‖) 0 / ‖z‖ * ‖z‖ = max (‖z‖ + D ‖z‖) 0 := fun z => by
    rcases eq_or_ne ‖z‖ 0 with h | h
    · rw [h, h₀]; simp
    · field_simp
  refine radial_core (by linarith) ?_ ?_
  · rw [hm, hm]
    refine (abs_max_sub_max_le_abs _ _ _).trans ?_
    have := hD ‖x‖ ‖y‖ (norm_nonneg _) (norm_nonneg _)
    calc |‖x‖ + D ‖x‖ - (‖y‖ + D ‖y‖)| = |(‖x‖ - ‖y‖) + (D ‖x‖ - D ‖y‖)| := by ring_nf
      _ ≤ |‖x‖ - ‖y‖| + |D ‖x‖ - D ‖y‖| := abs_add_le _ _
      _ ≤ _ := by linarith
  · calc _ ≤ (1 + L) * (1 + L) := mul_le_mul (hb x).2 (hb y).2 (hb y).1 (by linarith)
      _ = _ := by ring

/-- How far Pinch moves a point at radius `r`, for each unit of its amount. -/
noncomputable def pinchShift (R r : ℝ) : ℝ := r * max (1 - r / R) 0 ^ 2

theorem pinchShift_le {R : ℝ} (hR : 0 < R) {r s : ℝ} (hr : 0 ≤ r) (hs : 0 ≤ s) :
    |pinchShift R r - pinchShift R s| ≤ |r - s| := by
  wlog h : s ≤ r generalizing r s
  · rw [abs_sub_comm, abs_sub_comm r]; exact this hs hr (le_of_not_ge h)
  rw [abs_of_nonneg (sub_nonneg.2 h)]
  have e : ∀ q, 0 ≤ q → pinchShift R q = R * (q / R * max (1 - q / R) 0 ^ 2) := fun q _ => by
    unfold pinchShift; field_simp
  have key : ∀ a b : ℝ, 0 ≤ b → b ≤ a → |a * max (1 - a) 0 ^ 2 - b * max (1 - b) 0 ^ 2| ≤ a - b := by
    intro a b hb hab
    rcases le_total a 1 with ha | ha
    · rw [max_eq_left (by linarith), max_eq_left (by linarith)]
      rw [show a * (1 - a) ^ 2 - b * (1 - b) ^ 2 = (a - b) * (1 - 2 * (a + b) + (a ^ 2 + a * b + b ^ 2)) by ring,
        abs_mul, abs_of_nonneg (sub_nonneg.2 hab)]
      have : |1 - 2 * (a + b) + (a ^ 2 + a * b + b ^ 2)| ≤ 1 := by
        rw [abs_le]; constructor <;> nlinarith [mul_nonneg hb (hb.trans hab), sq_nonneg (a - b), sq_nonneg (a + b - 4 / 3),
          mul_nonneg (hb.trans hab) (sub_nonneg.2 ha), mul_nonneg hb (sub_nonneg.2 (hab.trans ha))]
      nlinarith [sub_nonneg.2 hab]
    · rw [max_eq_right (by linarith : 1 - a ≤ 0)]
      rcases le_total b 1 with hb' | hb'
      · rw [max_eq_left (by linarith)]
        have h1 : 0 ≤ b * (1 - b) ^ 2 := by positivity
        have h2 : b * (1 - b) ^ 2 ≤ 1 - b := by nlinarith [mul_nonneg hb (sub_nonneg.2 hb'), sq_nonneg (1 - b)]
        rw [show a * 0 ^ 2 - b * (1 - b) ^ 2 = -(b * (1 - b) ^ 2) by ring, abs_neg, abs_of_nonneg h1]; linarith
      · rw [max_eq_right (by linarith : 1 - b ≤ 0)]; simp; linarith
  rw [e r hr, e s hs, ← mul_sub, abs_mul, abs_of_pos hR]
  have := key (r / R) (s / R) (by positivity) (by gcongr)
  calc _ ≤ R * (r / R - s / R) := mul_le_mul_of_nonneg_left this hR.le
    _ = r - s := by field_simp

/-- LAW `pinch`. Pinch and Bulge stretch by at most one more than their amount. -/
theorem pinch_dist_le (a : ℝ) {R : ℝ} (hR : 0 < R) (x y : E) :
    ‖(x - (a * max (1 - ‖x‖ / R) 0 ^ 2) • x) - (y - (a * max (1 - ‖y‖ / R) 0 ^ 2) • y)‖ ≤ (1 + |a|) * ‖x - y‖ := by
  have h : ‖(max (1 - ‖x‖ / R) 0 ^ 2) • x - (max (1 - ‖y‖ / R) 0 ^ 2) • y‖ ≤ 1 * ‖x - y‖ := by
    refine radial_core zero_le_one ?_ ?_
    · have := pinchShift_le hR (norm_nonneg x) (norm_nonneg y)
      simp only [pinchShift] at this
      rw [one_mul, mul_comm _ ‖x‖, mul_comm _ ‖y‖]; exact this
    · have hb : ∀ z : E, 0 ≤ max (1 - ‖z‖ / R) 0 ^ 2 ∧ max (1 - ‖z‖ / R) 0 ^ 2 ≤ 1 := fun z => by
        have h₁ : max (1 - ‖z‖ / R) 0 ≤ 1 := max_le (by have : 0 ≤ ‖z‖ / R := by positivity
                                                        linarith) zero_le_one
        exact ⟨by positivity, pow_le_one₀ (le_max_right _ _) h₁⟩
      calc _ ≤ (1 : ℝ) * 1 := mul_le_mul (hb x).2 (hb y).2 (hb y).1 zero_le_one
        _ = _ := by ring
  have e : (x - (a * max (1 - ‖x‖ / R) 0 ^ 2) • x) - (y - (a * max (1 - ‖y‖ / R) 0 ^ 2) • y)
      = (x - y) - a • ((max (1 - ‖x‖ / R) 0 ^ 2) • x - (max (1 - ‖y‖ / R) 0 ^ 2) • y) := by
    rw [smul_sub, smul_smul, smul_smul]; abel
  rw [e]
  calc _ ≤ ‖x - y‖ + |a| * (1 * ‖x - y‖) := by
        refine (norm_sub_le _ _).trans ?_
        rw [norm_smul, Real.norm_eq_abs]
        gcongr
    _ = _ := by ring

/-- LAW `apart`. Two bumps that are never both there change no faster than one of them. With more, one at
a time joins the rest. -/
theorem apart_le {L c : ℝ} {f g : ℝ → ℝ} (hf : ∀ r s, |f r - f s| ≤ L * |r - s|) (hg : ∀ r s, |g r - g s| ≤ L * |r - s|)
    (hfc : ∀ r, c ≤ r → f r = 0) (hgc : ∀ r, r ≤ c → g r = 0) (r s : ℝ) :
    |(f r + g r) - (f s + g s)| ≤ L * |r - s| := by
  wlog h : s ≤ r generalizing r s
  · rw [abs_sub_comm, abs_sub_comm r]; exact this s r (le_of_not_ge h)
  rcases le_total r c with hr | hr
  · rw [hgc r hr, hgc s (h.trans hr), add_zero, add_zero]; exact hf r s
  rcases le_total c s with hs | hs
  · rw [hfc r hr, hfc s hs, zero_add, zero_add]; exact hg r s
  · rw [hfc r hr, hgc s hs, zero_add, add_zero]
    have h₁ := hg r c
    have h₂ := hf c s
    rw [hgc c le_rfl, sub_zero, abs_of_nonneg (sub_nonneg.2 hr)] at h₁
    rw [hfc c le_rfl, zero_sub, abs_neg, abs_of_nonneg (sub_nonneg.2 hs)] at h₂
    rw [abs_of_nonneg (sub_nonneg.2 h)]
    calc |g r - f s| ≤ |g r| + |f s| := abs_sub _ _
      _ ≤ L * (r - c) + L * (c - s) := add_le_add h₁ h₂
      _ = _ := by ring

theorem one_add_pow_mul_le {x : ℝ} (hx : 0 ≤ x) (n : ℕ) (h : n * x ≤ 1) : (1 + x) ^ n * (1 - n * x) ≤ 1 := by
  induction n with
  | zero => simp
  | succ n ih =>
    push_cast at h ⊢
    have h' : (n : ℝ) * x ≤ 1 := by nlinarith
    calc (1 + x) ^ (n + 1) * (1 - (n + 1) * x) = (1 + x) ^ n * ((1 + x) * (1 - (n + 1) * x)) := by ring
      _ ≤ (1 + x) ^ n * (1 - n * x) := by
        refine mul_le_mul_of_nonneg_left ?_ (by positivity)
        nlinarith [mul_nonneg (by positivity : (0 : ℝ) ≤ n + 1) (sq_nonneg x)]
      _ ≤ 1 := ih h'

theorem pow_growth_mono {r k ρ : ℝ} (hr : 0 ≤ r) (hrk : r ≤ k) (hρ : 0 ≤ ρ) (n : ℕ) :
    (r + ρ) ^ n - r ^ n ≤ (k + ρ) ^ n - k ^ n := by
  induction n with
  | zero => simp
  | succ n ih =>
    have h₁ : 0 ≤ (r + ρ) ^ n - r ^ n := sub_nonneg.2 (pow_le_pow_left₀ hr (by linarith) n)
    have h₂ : r ^ n ≤ k ^ n := pow_le_pow_left₀ hr hrk n
    calc (r + ρ) ^ (n + 1) - r ^ (n + 1) = (r + ρ) * ((r + ρ) ^ n - r ^ n) + ρ * r ^ n := by ring
      _ ≤ (k + ρ) * ((k + ρ) ^ n - k ^ n) + ρ * k ^ n :=
        add_le_add (mul_le_mul (by linarith) ih h₁ (by linarith)) (mul_le_mul_of_nonneg_left h₂ hρ)
      _ = _ := by ring

/-- LAW `power_carried`. How far a power grows a ball, in the form a shader carries: stretch `n·kⁿ⁻¹` and
bend `n / k`, for any `k` that is at least the point's size. -/
theorem power_carried (n : ℕ) {r k ρ : ℝ} (hr : 0 ≤ r) (hk : 0 < k) (hrk : r ≤ k) (hρ : 0 ≤ ρ)
    (h : (n + 1) / k * ρ < 1) :
    (r + ρ) ^ (n + 1) - r ^ (n + 1) ≤ carried ((n + 1) * k ^ n) ((n + 1) / k) ρ := by
  refine (pow_growth_mono hr hrk hρ (n + 1)).trans ?_
  have hx : ((n + 1 : ℕ) : ℝ) * (ρ / k) < 1 := by push_cast; calc _ = (n + 1) / k * ρ := by ring
                                                  _ < 1 := h
  have key := one_add_pow_mul_le (by positivity : 0 ≤ ρ / k) (n + 1) hx.le
  push_cast at key hx
  have e : (k + ρ) ^ (n + 1) = k ^ (n + 1) * (1 + ρ / k) ^ (n + 1) := by rw [← mul_pow]; congr 1; field_simp
  rw [carried, le_div_iff₀ (by linarith), e]
  have e₂ : (n + 1) / k * ρ = (n + 1) * (ρ / k) := by ring
  have e₃ : (n + 1) * k ^ n * ρ = k ^ (n + 1) * ((n + 1) * (ρ / k)) := by rw [pow_succ]; field_simp
  rw [e₂, e₃]
  have hkn : 0 < k ^ (n + 1) := by positivity
  nlinarith [mul_le_mul_of_nonneg_left key hkn.le]

/-- LAW `square_carried`. The same for a square, with less bend: `1 / k` for a stretch `k` of at least
twice the point's size. -/
theorem square_carried {r k ρ : ℝ} (hk : 0 < k) (hrk : 2 * r ≤ k) (hρ : 0 ≤ ρ) (h : 1 / k * ρ < 1) :
    (r + ρ) ^ 2 - r ^ 2 ≤ carried k (1 / k) ρ := by
  rw [carried, le_div_iff₀ (by linarith)]
  have h' : ρ < k := by rwa [one_div, inv_mul_lt_iff₀ hk, mul_one] at h
  have e : ((r + ρ) ^ 2 - r ^ 2) * (1 - 1 / k * ρ) = ρ * ((2 * r + ρ) * (k - ρ)) / k := by field_simp; ring
  rw [e, div_le_iff₀ hk]
  have : (2 * r + ρ) * (k - ρ) ≤ k * k := by
    nlinarith [mul_le_mul_of_nonneg_right hrk (sub_nonneg.2 h'.le), sq_nonneg ρ]
  nlinarith [mul_le_mul_of_nonneg_left this hρ]

/-- A chord is at least `sin h / h` of its arc, for arcs of at most `2h`. -/
theorem sinc_mul_le {h δ : ℝ} (h₀ : 0 < h) (h₁ : h ≤ Real.pi / 2) (hδ : |δ| ≤ h) :
    Real.sin h / h * |δ| ≤ |Real.sin δ| := by
  have hs : |Real.sin δ| = Real.sin |δ| := by
    rcases abs_cases δ with ⟨e, hd⟩ | ⟨e, hd⟩
    · rw [e, abs_of_nonneg (Real.sin_nonneg_of_nonneg_of_le_pi hd (by rw [e] at hδ; linarith [Real.pi_pos]))]
    · rw [e, Real.sin_neg, abs_of_nonpos]
      have := Real.sin_nonneg_of_nonneg_of_le_pi (by linarith : 0 ≤ -δ) (by rw [e] at hδ; linarith [Real.pi_pos])
      rw [Real.sin_neg] at this; linarith
  rw [hs]
  have hb : |δ| / h ≤ 1 := by rwa [div_le_one h₀]
  have hc := strictConcaveOn_sin_Icc.concaveOn.2 (show (0 : ℝ) ∈ Set.Icc 0 Real.pi from ⟨le_rfl, Real.pi_pos.le⟩)
    (show h ∈ Set.Icc 0 Real.pi from ⟨h₀.le, by linarith [Real.pi_pos]⟩)
    (sub_nonneg.2 hb) (by positivity : 0 ≤ |δ| / h) (by ring)
  simp only [smul_eq_mul, mul_zero, Real.sin_zero, zero_add] at hc
  rw [show |δ| / h * h = |δ| by field_simp] at hc
  calc _ = |δ| / h * Real.sin h := by ring
    _ ≤ _ := hc

/-- LAW `ring_carried`. Unrolling a ring of radius `R`: at radius `r` it stretches by the larger of 1 and
`R / (σ·r)`, where `σ` is the least a chord is for its arc, and bends like a radial fold. -/
theorem ring_carried {R r s α β h ρ : ℝ} (hR : 0 ≤ R) (h₀ : 0 < h) (h₁ : h ≤ Real.pi / 2) (hs : 0 ≤ s)
    (hα : |α - β| ≤ 2 * h) (hd : (r - s) ^ 2 + 4 * r * s * Real.sin ((α - β) / 2) ^ 2 ≤ ρ ^ 2) (hρ : 0 ≤ ρ) (hr : ρ < r) :
    √((r - s) ^ 2 + (R * (α - β)) ^ 2) ≤
      max 1 (R / (Real.sin h / h) / r) * (r / (r - ρ)) * √((r - s) ^ 2 + 4 * r * s * Real.sin ((α - β) / 2) ^ 2) := by
  have hr₀ : 0 < r := hρ.trans_lt hr
  have hrd : 0 < r - ρ := sub_pos.2 hr
  have hsin : 0 < Real.sin h := Real.sin_pos_of_pos_of_lt_pi h₀ (by linarith [Real.pi_pos])
  set σ := Real.sin h / h with hσ
  have hσ₀ : 0 < σ := by positivity
  set q := Real.sin ((α - β) / 2) with hq
  have hrs : r - ρ ≤ s := by
    have : (r - s) ^ 2 ≤ ρ ^ 2 := by nlinarith [mul_nonneg (mul_nonneg hr₀.le hs) (sq_nonneg q)]
    linarith [abs_le_of_sq_le_sq' this hρ |>.2]
  have hc : σ * |(α - β) / 2| ≤ |q| := sinc_mul_le h₀ h₁ (by rw [abs_div, abs_two]; linarith)
  have hc2 : σ ^ 2 * (α - β) ^ 2 ≤ 4 * q ^ 2 := by
    have := pow_le_pow_left₀ (by positivity) hc 2
    rw [mul_pow, sq_abs, sq_abs, div_pow (α - β)] at this; linarith
  set M := max 1 (R / σ / r) * (r / (r - ρ)) with hM
  have hf : 1 ≤ r / (r - ρ) := by rw [le_div_iff₀ hrd]; linarith
  have hM₁ : 1 ≤ M := by nlinarith [le_max_left 1 (R / σ / r)]
  have hM₂ : R / σ ≤ M * (r - ρ) := by
    calc R / σ = R / σ / r * r := by field_simp
      _ ≤ max 1 (R / σ / r) * r := mul_le_mul_of_nonneg_right (le_max_right _ _) hr₀.le
      _ = M * (r - ρ) := by rw [hM]; field_simp
  have hRM : R ^ 2 ≤ M ^ 2 * σ ^ 2 * (r * s) := by
    have h₂ : R ≤ M * (r - ρ) * σ := by rwa [div_le_iff₀ hσ₀] at hM₂
    have h₃ : (r - ρ) ^ 2 ≤ r * s := by nlinarith
    calc R ^ 2 ≤ (M * (r - ρ) * σ) ^ 2 := pow_le_pow_left₀ hR h₂ 2
      _ = M ^ 2 * σ ^ 2 * (r - ρ) ^ 2 := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_left h₃ (by positivity)
  refine Real.sqrt_le_iff.2 ⟨by positivity, ?_⟩
  rw [mul_pow M, Real.sq_sqrt (by positivity)]
  have h₄ : (R * (α - β)) ^ 2 ≤ M ^ 2 * (4 * r * s * q ^ 2) := by
    calc (R * (α - β)) ^ 2 = R ^ 2 * (α - β) ^ 2 := by ring
      _ ≤ M ^ 2 * σ ^ 2 * (r * s) * (α - β) ^ 2 := mul_le_mul_of_nonneg_right hRM (sq_nonneg _)
      _ = M ^ 2 * (r * s) * (σ ^ 2 * (α - β) ^ 2) := by ring
      _ ≤ M ^ 2 * (r * s) * (4 * q ^ 2) := mul_le_mul_of_nonneg_left hc2 (by positivity)
      _ = _ := by ring
  nlinarith [mul_le_mul_of_nonneg_right (one_le_pow₀ hM₁ (n := 2)) (sq_nonneg (r - s))]

/-- LAW `turn4`. A turn of a hypersphere through the fourth dimension, seen in space, is an inversion about
`(c / s)·a` of radius `1 / s`, then a mirror across the plane `a` stands on. (`y` is written as that centre and `v`.) -/
theorem turn4_eq {a v : E} {c s : ℝ} (ha : ‖a‖ = 1) (hs : s ≠ 0) (hcs : c ^ 2 + s ^ 2 = 1) (hv : v ≠ 0) :
    let y := (c / s) • a + v
    let w := (c / s) • a + (1 / s ^ 2 / ‖v‖ ^ 2) • v
    (1 / ‖c • a - s • y‖ ^ 2) • (y - (2 * ⟪y, a⟫ * s ^ 2 + (‖y‖ ^ 2 - 1) * s * c) • a) = w - (2 * ⟪w, a⟫) • a := by
  intro y w
  have hv' : ‖v‖ ≠ 0 := norm_ne_zero_iff.2 hv
  have haa : ⟪a, a⟫ = 1 := by rw [real_inner_self_eq_norm_sq, ha]; norm_num
  have h₁ : c • a - s • y = -(s • v) := by
    simp only [y]; rw [smul_add, smul_smul, mul_div_cancel₀ _ hs]; abel
  have h₂ : ‖c • a - s • y‖ ^ 2 = s ^ 2 * ‖v‖ ^ 2 := by
    rw [h₁, norm_neg, norm_smul, mul_pow, Real.norm_eq_abs, sq_abs]
  have h₃ : ⟪y, a⟫ = c / s + ⟪v, a⟫ := by simp only [y]; rw [inner_add_left, real_inner_smul_left, haa, mul_one]
  have h₄ : ‖y‖ ^ 2 = (c / s) ^ 2 + 2 * (c / s) * ⟪v, a⟫ + ‖v‖ ^ 2 := by
    simp only [y]
    rw [norm_add_sq_real, norm_smul, mul_pow, ha, Real.norm_eq_abs, sq_abs, real_inner_smul_left, real_inner_comm]; ring
  have h₅ : ⟪w, a⟫ = c / s + 1 / s ^ 2 / ‖v‖ ^ 2 * ⟪v, a⟫ := by
    simp only [w]; rw [inner_add_left, real_inner_smul_left, real_inner_smul_left, haa, mul_one]
  have h₆ : 2 * ⟪y, a⟫ * s ^ 2 + (‖y‖ ^ 2 - 1) * s * c = 2 * ⟪v, a⟫ + c / s + s * c * ‖v‖ ^ 2 := by
    rw [h₃, h₄]; field_simp; linear_combination (c + 2 * s * ⟪v, a⟫) * hcs
  rw [h₂, h₆, h₅]
  simp only [y, w]
  match_scalars <;> field_simp <;> ring

end Threshold
