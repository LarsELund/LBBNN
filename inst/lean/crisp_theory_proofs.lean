import Mathlib.Data.Finset.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic

namespace SymbolicLBBNN.CRISP

/-! ### Part 1: PAC-Bayes Oracle Inequality & Localized Gaussian KL (Proposition 1) -/

/-- Exact Bernstein temperature calibration: choosing `C_B = max c ((3/2) * V)` and
    `lam = n / C_B` guarantees both `(lam / n) * c ≤ 1` (so `psi(t*c) ≤ 3/4`) and
    `(3/4) * (lam / n) * V ≤ 1/2` (yielding contraction factor `1 - 1/2 = 1/2`). -/
theorem bernstein_temperature_calibration
    {n c V : ℝ} (hn : 0 < n) (hc : 0 < c) (_hV : 0 < V) :
    let C_B := max c ((3 / 2 : ℝ) * V)
    let lam := n / C_B
    0 < C_B ∧ 0 < lam ∧ (lam / n) * c ≤ 1 ∧ (3 / 4 : ℝ) * (lam / n) * V ≤ 1 / 2 := by
  intro C_B lam
  have hCB_pos : 0 < C_B := lt_of_lt_of_le hc (le_max_left _ _)
  have hlam_pos : 0 < lam := div_pos hn hCB_pos
  have hdiv : lam / n = 1 / C_B := by
    dsimp only [lam]
    field_simp [hn.ne', hCB_pos.ne']
  have h1 : (lam / n) * c ≤ 1 := by
    rw [hdiv]
    have hmul : (1 / C_B) * c = c / C_B := by ring
    rw [hmul]
    exact (div_le_one hCB_pos).2 (le_max_left _ _)
  have h2 : (3 / 4 : ℝ) * (lam / n) * V ≤ 1 / 2 := by
    rw [hdiv]
    have hV_le : (3 / 2 : ℝ) * V ≤ C_B := le_max_right _ _
    have h3 : (3 / 4 : ℝ) * (1 / C_B) * V = ((3 / 2 : ℝ) * V) / (2 * C_B) := by ring
    rw [h3]
    rw [div_le_div_iff₀ (by positivity) (by norm_num : (0 : ℝ) < 2)]
    linarith
  exact ⟨hCB_pos, hlam_pos, h1, h2⟩

/-- Fast-rate PAC-Bayes oracle inequality (algebraic core of Proposition 1(b)). -/
theorem pac_bayes_fast_rate_oracle
    {α lam EQ EQ0 EhatQ EhatQ0 KLQ KLQ0 Ldel : ℝ}
    (hα_lt : α < 1) (hlam : 0 < lam)
    (h_upper : (1 - α) * EQ ≤ EhatQ + (KLQ + Ldel) / lam)
    (h_lower : EhatQ0 ≤ (1 + α) * EQ0 + Ldel / lam) :
    let Δ_opt := (EhatQ + KLQ / lam) - (EhatQ0 + KLQ0 / lam)
    EQ ≤ ((1 + α) / (1 - α)) * EQ0
         + (KLQ0 + 2 * Ldel) / ((1 - α) * lam)
         + Δ_opt / (1 - α) := by
  intro Δ_opt
  have h1mα : 0 < 1 - α := sub_pos.mpr hα_lt
  have h_step : (1 - α) * EQ ≤ (1 + α) * EQ0 + (KLQ0 + 2 * Ldel) / lam + Δ_opt := by
    have h_id : EhatQ + (KLQ + Ldel) / lam
                = EhatQ0 + KLQ0 / lam + Ldel / lam + Δ_opt := by
      dsimp only [Δ_opt]
      ring
    have h_comb : (1 - α) * EQ ≤ EhatQ0 + KLQ0 / lam + Ldel / lam + Δ_opt := by
      linarith [h_upper, h_id]
    have h_add : (KLQ0 + 2 * Ldel) / lam = KLQ0 / lam + Ldel / lam + Ldel / lam := by ring
    linarith [h_comb, h_lower, h_add]
  have h_div : EQ ≤ ((1 + α) * EQ0 + (KLQ0 + 2 * Ldel) / lam + Δ_opt) / (1 - α) :=
    (le_div_iff₀ h1mα).2 (by linarith)
  have h_rew :
      ((1 + α) * EQ0 + (KLQ0 + 2 * Ldel) / lam + Δ_opt) / (1 - α)
      = ((1 + α) / (1 - α)) * EQ0
        + (KLQ0 + 2 * Ldel) / ((1 - α) * lam)
        + Δ_opt / (1 - α) := by
    field_simp [h1mα.ne', hlam.ne']
  linarith [h_div, h_rew]

/-- Specialization of `pac_bayes_fast_rate_oracle` to `α = 1/2` and `lam = n / C_B`. -/
theorem pac_bayes_oracle_half
    {n C_B EQ EQ0 EhatQ EhatQ0 KLQ KLQ0 Ldel : ℝ}
    (hn : 0 < n) (hCB : 0 < C_B)
    (h_upper : (1 / 2 : ℝ) * EQ ≤ EhatQ + (C_B / n) * (KLQ + Ldel))
    (h_lower : EhatQ0 ≤ (3 / 2 : ℝ) * EQ0 + (C_B / n) * Ldel) :
    let Δ_opt := (EhatQ + (C_B / n) * KLQ) - (EhatQ0 + (C_B / n) * KLQ0)
    EQ ≤ 3 * EQ0 + (2 * C_B / n) * (KLQ0 + 2 * Ldel) + 2 * Δ_opt := by
  intro Δ_opt
  have hlam : 0 < n / C_B := div_pos hn hCB
  have h_up' : (1 - (1 / 2 : ℝ)) * EQ ≤ EhatQ + (KLQ + Ldel) / (n / C_B) := by
    have : (KLQ + Ldel) / (n / C_B) = (C_B / n) * (KLQ + Ldel) := by
      field_simp [hn.ne', hCB.ne']
    linarith
  have h_lo' : EhatQ0 ≤ (1 + (1 / 2 : ℝ)) * EQ0 + Ldel / (n / C_B) := by
    have : Ldel / (n / C_B) = (C_B / n) * Ldel := by
      field_simp [hn.ne', hCB.ne']
    linarith
  have h_main := pac_bayes_fast_rate_oracle (α := 1 / 2) (lam := n / C_B) (KLQ0 := KLQ0)
    (by norm_num) hlam h_up' h_lo'
  dsimp only at h_main
  have h_eq1 : (1 + (1 / 2 : ℝ)) / (1 - (1 / 2 : ℝ)) = 3 := by norm_num
  have h_eq2 : (KLQ0 + 2 * Ldel) / ((1 - (1 / 2 : ℝ)) * (n / C_B))
               = (2 * C_B / n) * (KLQ0 + 2 * Ldel) := by
    field_simp [hn.ne', hCB.ne']
    ring
  have h_eq3 : ((EhatQ + KLQ / (n / C_B)) - (EhatQ0 + KLQ0 / (n / C_B))) / (1 - (1 / 2 : ℝ))
               = 2 * Δ_opt := by
    dsimp only [Δ_opt]
    field_simp [hn.ne', hCB.ne']
    ring
  linarith [h_main, h_eq1, h_eq2, h_eq3]

/-- Exact upper bound on the localized oracle Gaussian KL term when `τ² = σ_w² / n` (`n ≥ 1`). -/
theorem localized_gaussian_kl_bound
    {k0 n σw norm2 : ℝ} (hk0 : 0 ≤ k0) (hn : 1 ≤ n) (hσ : 0 < σw) :
    let τ2 := σw ^ 2 / n
    (1 / 2 : ℝ) * (norm2 / σw ^ 2 + k0 * (τ2 / σw ^ 2) - k0 + k0 * Real.log (σw ^ 2 / τ2))
      ≤ norm2 / (2 * σw ^ 2) + (k0 / 2) * Real.log n := by
  intro τ2
  have hn_pos : 0 < n := lt_of_lt_of_le zero_lt_one hn
  have hσ2_pos : 0 < σw ^ 2 := sq_pos_of_pos hσ
  have h_ratio1 : τ2 / σw ^ 2 = 1 / n := by
    dsimp only [τ2]
    field_simp [hn_pos.ne', hσ2_pos.ne']
  have h_ratio2 : σw ^ 2 / τ2 = n := by
    dsimp only [τ2]
    field_simp [hn_pos.ne', hσ2_pos.ne']
  rw [h_ratio1, h_ratio2]
  have h_alg :
      (1 / 2 : ℝ) * (norm2 / σw ^ 2 + k0 * (1 / n) - k0 + k0 * Real.log n)
      = norm2 / (2 * σw ^ 2) + (k0 / 2) * Real.log n + (1 / 2 : ℝ) * (k0 * (1 / n) - k0) := by
    ring
  have h_nonpos : k0 * (1 / n) - k0 ≤ 0 := by
    have h1n : 1 / n ≤ 1 := (div_le_one hn_pos).2 hn
    nlinarith
  linarith [h_alg, h_nonpos]

/-! ### Part 2: Single-Pass Top-Down Pruning Irreducibility (Proposition 2(a)) -/

section GreedyPruning

variable {α : Type*} [DecidableEq α]

def greedySweep (act : Finset α → Finset α) (Exact : Finset α → Prop)
    [DecidablePred Exact] : List α → Finset α → Finset α
  | [], S => S
  | e :: rest, S =>
      let S' := if e ∈ S ∧ Exact (act (S.erase e)) then act (S.erase e) else S
      greedySweep act Exact rest S'

lemma greedySweep_sub
    (act : Finset α → Finset α) (Exact : Finset α → Prop) [DecidablePred Exact]
    (h_sub : ∀ T, act T ⊆ T) :
    ∀ (edges : List α) (S : Finset α), greedySweep act Exact edges S ⊆ S
  | [], S => Finset.Subset.refl S
  | e :: rest, S => by
      dsimp only [greedySweep]
      split_ifs with h
      · exact (greedySweep_sub act Exact h_sub rest (act (S.erase e))).trans
          ((h_sub (S.erase e)).trans (Finset.erase_subset e S))
      · exact greedySweep_sub act Exact h_sub rest S

lemma greedySweep_exact
    (act : Finset α → Finset α) (Exact : Finset α → Prop) [DecidablePred Exact] :
    ∀ (edges : List α) (S : Finset α), Exact S → Exact (greedySweep act Exact edges S)
  | [], S, hS => hS
  | e :: rest, S, hS => by
      dsimp only [greedySweep]
      split_ifs with h
      · exact greedySweep_exact act Exact rest (act (S.erase e)) h.2
      · exact greedySweep_exact act Exact rest S hS

lemma greedySweep_act
    (act : Finset α → Finset α) (Exact : Finset α → Prop) [DecidablePred Exact]
    (h_idem : ∀ T, act (act T) = act T) :
    ∀ (edges : List α) (S : Finset α), act S = S →
      act (greedySweep act Exact edges S) = greedySweep act Exact edges S
  | [], S, hS => hS
  | e :: rest, S, hS => by
      dsimp only [greedySweep]
      split_ifs with h
      · exact greedySweep_act act Exact h_idem rest (act (S.erase e)) (h_idem _)
      · exact greedySweep_act act Exact h_idem rest S hS

lemma greedySweep_eliminates_redundant
    (act : Finset α → Finset α) (Exact : Finset α → Prop) [DecidablePred Exact]
    (h_sub : ∀ T, act T ⊆ T)
    (h_mono_act : ∀ {T₁ T₂}, T₁ ⊆ T₂ → act T₁ ⊆ act T₂)
    (h_mono_ex : ∀ {T₁ T₂}, T₁ ⊆ T₂ → Exact T₁ → Exact T₂) :
    ∀ (edges : List α) (S M' : Finset α) (e : α),
      e ∈ edges →
      act M' = M' →
      Exact M' →
      M' ⊆ greedySweep act Exact edges S →
      e ∉ M' →
      e ∉ greedySweep act Exact edges S
  | [], _, _, _, he, _, _, _, _ => by simp at he
  | a :: rest, S, M', e, he, hM'_act, hM'_ex, hM'_sub, he_not => by
      dsimp only [greedySweep] at hM'_sub ⊢
      rcases List.mem_cons.mp he with rfl | he_rest
      · by_cases ha : e ∈ S
        · have hM'_in_S : M' ⊆ S := by
            have h_all : greedySweep act Exact rest
                (if e ∈ S ∧ Exact (act (S.erase e)) then act (S.erase e) else S) ⊆ S := by
              split_ifs with h
              · exact (greedySweep_sub act Exact h_sub rest _).trans
                  ((h_sub _).trans (Finset.erase_subset e S))
              · exact greedySweep_sub act Exact h_sub rest S
            exact hM'_sub.trans h_all
          have hM'_erase : M' ⊆ S.erase e :=
            Finset.subset_erase.mpr ⟨hM'_in_S, he_not⟩
          have hM'_act_sub : M' ⊆ act (S.erase e) := by
            rw [← hM'_act]
            exact h_mono_act hM'_erase
          have h_ex_erase : Exact (act (S.erase e)) :=
            h_mono_ex hM'_act_sub hM'_ex
          rw [ite_eq_left ⟨ha, h_ex_erase⟩]
          intro ha_in
          have ha_in_act : e ∈ act (S.erase e) :=
            greedySweep_sub act Exact h_sub rest (act (S.erase e)) ha_in
          have ha_in_erase : e ∈ S.erase e := h_sub (S.erase e) ha_in_act
          exact (Finset.mem_erase.mp ha_in_erase).1 rfl
        · have h_cond : ¬ (e ∈ S ∧ Exact (act (S.erase e))) := fun h => ha h.1
          rw [ite_eq_right h_cond]
          intro ha_in
          exact ha (greedySweep_sub act Exact h_sub rest S ha_in)
      · exact greedySweep_eliminates_redundant act Exact h_sub h_mono_act h_mono_ex
          rest _ M' e he_rest hM'_act hM'_ex hM'_sub he_not

theorem single_pass_pruning_irreducible
    (act : Finset α → Finset α) (Exact : Finset α → Prop) [DecidablePred Exact]
    (h_sub : ∀ T, act T ⊆ T)
    (h_mono_act : ∀ {T₁ T₂}, T₁ ⊆ T₂ → act T₁ ⊆ act T₂)
    (h_idem : ∀ T, act (act T) = act T)
    (h_mono_ex : ∀ {T₁ T₂}, T₁ ⊆ T₂ → Exact T₁ → Exact T₂)
    (edges : List α) (S : Finset α)
    (h_cover : ∀ e ∈ S, e ∈ edges)
    (hS_act : act S = S) (hS_ex : Exact S) :
    let S_star := greedySweep act Exact edges S
    S_star ⊆ S ∧
    act S_star = S_star ∧
    Exact S_star ∧
    ∀ M', act M' = M' → Exact M' → M' ⊆ S_star → M' = S_star := by
  intro S_star
  refine ⟨greedySweep_sub act Exact h_sub edges S,
          greedySweep_act act Exact h_idem edges S hS_act,
          greedySweep_exact act Exact edges S hS_ex, ?_⟩
  intro M' hM'_act hM'_ex hM'_sub
  apply Finset.Subset.antisymm hM'_sub
  intro e he_star
  by_contra he_not
  have he_S : e ∈ S := greedySweep_sub act Exact h_sub edges S he_star
  have he_edges : e ∈ edges := h_cover e he_S
  exact greedySweep_eliminates_redundant act Exact h_sub h_mono_act h_mono_ex
    edges S M' e he_edges hM'_act hM'_ex hM'_sub he_not he_star

end GreedyPruning

/-! ### Part 3: Asymptotic Laplace-Score Dominance Lemmas (Proposition 2(a)-(b)) -/

theorem laplace_score_prefers_parsimony
    {ll_sub ll_sup k_sub k_sup logn prior_sub prior_sup ε_n C_p : ℝ}
    (h_k : k_sub + 1 ≤ k_sup)
    (h_logn_pos : 0 < logn)
    (h_ll : ll_sup - ll_sub ≤ ε_n)
    (h_prior : prior_sup - prior_sub ≤ C_p)
    (h_dom : ε_n + C_p < (1 / 2 : ℝ) * logn) :
    ll_sup - (k_sup / 2) * logn + prior_sup <
    ll_sub - (k_sub / 2) * logn + prior_sub := by
  have hk_gap : (1 / 2 : ℝ) * logn ≤ ((k_sup - k_sub) / 2) * logn := by
    have : (1 : ℝ) ≤ k_sup - k_sub := by linarith
    nlinarith
  nlinarith

theorem laplace_score_rejects_misspecified
    {ll_ex ll_mis ll_star k_ex k_mis n logn Δ K_max prior_mis prior_ex C_p : ℝ}
    (h_ex : ll_star ≤ ll_ex)
    (h_mis : ll_mis - ll_star ≤ -(Δ / 2) * n)
    (h_kex : k_ex ≤ K_max)
    (h_kmis : 0 ≤ k_mis)
    (h_logn : 0 ≤ logn)
    (h_prior_diff : prior_mis - prior_ex ≤ C_p)
    (h_dom : (K_max / 2) * logn + C_p < (Δ / 2) * n) :
    ll_mis - (k_mis / 2) * logn + prior_mis <
    ll_ex - (k_ex / 2) * logn + prior_ex := by
  have h1 : (k_ex / 2) * logn ≤ (K_max / 2) * logn := by nlinarith
  have h2 : 0 ≤ (k_mis / 2) * logn := by nlinarith
  nlinarith

end SymbolicLBBNN.CRISP
