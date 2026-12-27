import ThresholdProofs.Folded
import ThresholdProofs.Engine

/-!
# A whole scene behind mirrors

Mirrors that all go through one point fold the scene for every ray. A ray is reflected where it meets one (`folded_piece`,
`side_kept`), and marched in between. What is new here is that the march itself needs no rule for them: a step may pass any
number of mirrors, whole or in part.
-/

namespace Threshold

open Set Metric
open scoped RealInnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- A map made by the amount `a`: 0 leaves space alone, 1 is the whole map. -/
def partWay (a : ℝ) (F : E → E) (x : E) : E := x + a • (F x - x)

/-- LAW `partWay_dist_le`. Part of a map that brings no two points further apart does not either. -/
theorem partWay_dist_le {F : E → E} (hF : ∀ x y, dist (F x) (F y) ≤ dist x y) {a : ℝ} (h0 : 0 ≤ a) (h1 : a ≤ 1) (x y : E) :
    dist (partWay a F x) (partWay a F y) ≤ dist x y := by
  have e : partWay a F x - partWay a F y = (1 - a) • (x - y) + a • (F x - F y) := by
    simp only [partWay]; module
  have h := hF x y
  rw [dist_eq_norm, dist_eq_norm] at h ⊢
  rw [e]
  calc ‖(1 - a) • (x - y) + a • (F x - F y)‖
      ≤ ‖(1 - a) • (x - y)‖ + ‖a • (F x - F y)‖ := norm_add_le _ _
    _ = (1 - a) * ‖x - y‖ + a * ‖F x - F y‖ := by
        rw [norm_smul, norm_smul, Real.norm_of_nonneg (by linarith), Real.norm_of_nonneg h0]
    _ ≤ (1 - a) * ‖x - y‖ + a * ‖x - y‖ := by gcongr
    _ = ‖x - y‖ := by ring

/-- LAW `mirrored_step`. The distance at the folded point is a safe step for the ray in front of the mirrors, however many of
them it passes on the way. -/
theorem mirrored_step {mirrors : List E} (hn : ∀ n ∈ mirrors, ‖n‖ = 1) {a : ℝ} (h0 : 0 ≤ a) (h1 : a ≤ 1) {S : Set E}
    {o d : E} (hd : ‖d‖ = 1) {t e : ℝ} (he : ∀ s ∈ S, e ≤ dist (partWay a (foldAll mirrors) (ray o d t)) s) :
    Clear (partWay a (foldAll mirrors) ⁻¹' S) (ray o d) t (t + e) := fun τ h₁ h₂ hτ => by
  have h := (he _ hτ).trans (partWay_dist_le (foldAll_dist_le mirrors hn) h0 h1 _ _)
  have hr : dist (ray o d t) (ray o d τ) = |t - τ| := by
    rw [dist_eq_norm, show ray o d t - ray o d τ = (t - τ) • d by simp only [ray]; module, norm_smul, hd, mul_one, Real.norm_eq_abs]
  rw [hr, abs_sub_comm, abs_of_nonneg (by linarith)] at h
  linarith

/-- LAW `mirrored_ball`. Mirrors through one point, here the origin, keep the distance to it. So all images of what lies in a
ball around it lie in that ball. -/
theorem mirrored_ball {mirrors : List E} (hn : ∀ n ∈ mirrors, ‖n‖ = 1) (x : E) : ‖foldAll mirrors x‖ = ‖x‖ := by
  induction mirrors generalizing x with
  | nil => rfl
  | cons n rest ih =>
    change ‖foldAll rest (mirrorFold n x)‖ = ‖x‖
    rw [ih fun m hm => hn m (List.mem_cons_of_mem _ hm)]
    have h1 := hn n List.mem_cons_self
    rcases le_total 0 ⟪x, n⟫ with h | h
    · rw [mirrorFold_of_nonneg h]
    · rw [mirrorFold_of_nonpos h, ← sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _), mirror, norm_sub_sq_real,
        real_inner_smul_right, norm_smul, h1, mul_one, Real.norm_eq_abs, sq_abs]
      ring

end Threshold
