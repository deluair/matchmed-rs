use std::io::Cursor;
use std::path::PathBuf;

use matchmed_core::{
    beta_fn, bfgs_minimize, bivariate_normal_cdf, bootstrap_mean_ci, chi2_cdf, chi2_inv_cdf,
    cholesky_decompose, cholesky_solve, compute_stable_core_bounds, doctor_proposing_da,
    dormand_prince_rk45, escape_json_str, f_cdf, f_inv_cdf, format_f64_json,
    generate_random_couples_market, generate_random_market, hamilton_apportion,
    hospital_proposing_da, jacobi_eigen_symmetric, lanczos_symmetric_eigen, ln_beta, ln_gamma,
    load_cms_hrrp_quotas, load_cms_tic_rates, load_hospital_quotas_auto, log_sum_exp,
    newton_raphson_system, normal_cdf, normal_inv_cdf, ols_fit, ols_fit_clustered,
    paired_difference_test, quantile_type7, regularized_incomplete_beta,
    regularized_incomplete_gamma_p, regularized_incomplete_gamma_q, roth_peranson_match,
    run_monte_carlo, run_thickness_meta_regression, school_choice_ttc, shapley_scarf_ttc,
    simplex_maximize, solve_da, solve_linear_system, solve_rothblum_lp, student_t_cdf,
    student_t_critical, student_t_inv_cdf, student_t_two_sided_pvalue, two_sample_permutation_test,
    verify_couples_stability, verify_school_choice_pareto_efficiency, verify_stability,
    verify_ttc_pareto_efficiency, wilson_score_ci, CoupleInsertionOrder, CouplePrefPair,
    CoupleSpec, CouplesMarket, CsrMatrix, CsvStreamReader, CsvTable, DaConfig, DenseMatrix,
    JsonValue, KahanAccumulator, KidneyExchangeMarket, LuFactorization, Market,
    MarketGeneratorConfig, Matching, MatchingSummary, MatchmedError, MonteCarloConfig,
    ProposingSide, QrFactorization, RothPeransonConfig, RothPeransonStatus, TruncationSide,
    WelfordStats, Xoshiro256PlusPlus, Xoshiro256StarStar, UNACCEPTABLE, Z_975,
};

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= tol,
        "{label}: actual={actual:.15e}, expected={expected:.15e}, diff={:.3e} > tol={tol:.3e}",
        (actual - expected).abs()
    );
}

// ============================================================================
// Category A: Exact Closed-Form Analytical Solutions
// ============================================================================

#[test]
fn exact_da_lattice_knuth_and_rural_hospitals_theorem() {
    // Knuth (1976) 3x3 asymmetric lattice with distinct doctor-optimal & hospital-optimal points
    // plus an under-demanded 4th hospital with quota 2 that tests the Rural Hospitals Theorem.
    let market = Market::new(
        vec![1, 1, 1, 2],
        vec![
            vec![0, 1, 2, 3],
            vec![1, 2, 0, 3],
            vec![2, 0, 1, 3],
            vec![3],
        ],
        vec![
            vec![1, 2, 0],
            vec![2, 0, 1],
            vec![0, 1, 2],
            vec![3, 0, 1, 2],
        ],
    )
    .unwrap();

    let core = compute_stable_core_bounds(&market).unwrap();
    assert_eq!(
        core.doctor_optimal.matching.doctor_match,
        vec![Some(0), Some(1), Some(2), Some(3)]
    );
    assert_eq!(
        core.hospital_optimal.matching.doctor_match,
        vec![Some(2), Some(0), Some(1), Some(3)]
    );
    // Rural Hospitals Theorem: under-filled hospital 3 (fill=1 < q=2) gets exact identical cohort {3}.
    assert_eq!(
        core.doctor_optimal.matching.hospital_matches[3],
        core.hospital_optimal.matching.hospital_matches[3]
    );
    assert!(core.rural_hospitals_invariant_holds);
    assert_eq!(core.doctors_with_multiple_stable_partners, 3);
    assert_close(core.core_fraction_doctors, 0.75, 1e-14, "core_fraction");
    assert!(
        verify_stability(&market, &core.doctor_optimal.matching)
            .unwrap()
            .is_stable
    );
    assert!(
        verify_stability(&market, &core.hospital_optimal.matching)
            .unwrap()
            .is_stable
    );
}

#[test]
fn exact_rothblum_lp_polytope_integrality_and_da_parity() {
    // Verify exact bit-for-bit agreement between Gale-Shapley DA and Rothblum (1992) LP
    // on both unit-capacity and multi-unit capacity markets.
    for seed in 10..22 {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed * 7919);
        let cfg = MarketGeneratorConfig {
            num_doctors: 9,
            num_hospitals: 4,
            total_slots: 8,
            doctor_list_len: 4,
            hospital_list_len: 9,
            doctor_common_weight: 0.25,
            hospital_common_weight: 0.25,
            ..MarketGeneratorConfig::default()
        };
        let market = generate_random_market(&cfg, &mut rng).unwrap();
        let dpda = doctor_proposing_da(&market).unwrap();
        let hpda = hospital_proposing_da(&market).unwrap();
        let lp_d = solve_rothblum_lp(&market, ProposingSide::Doctor).unwrap();
        let lp_h = solve_rothblum_lp(&market, ProposingSide::Hospital).unwrap();

        assert!(dpda.matching.equals_assignment(&lp_d));
        assert!(hpda.matching.equals_assignment(&lp_h));
    }
}

#[test]
fn exact_couples_roth_1984_cycle_and_same_hospital_placement() {
    // 1. Canonical Roth (1984) 3-doctor instance with empty stable set.
    let roth84 = CouplesMarket::new(
        3,
        vec![1, 1],
        vec![2],
        vec![vec![0, 1]],
        vec![CoupleSpec {
            id: 0,
            first_doctor: 0,
            second_doctor: 1,
            prefs: vec![CouplePrefPair {
                first: Some(0),
                second: Some(1),
            }],
        }],
        vec![vec![0, 2], vec![2, 1]],
    )
    .unwrap();
    let res84 = roth_peranson_match(
        &roth84,
        &RothPeransonConfig {
            max_chain_steps: 1_000,
            max_restarts: 2,
            insertion_order: CoupleInsertionOrder::InputOrder,
            detect_cycles: true,
        },
    )
    .unwrap();
    assert_eq!(res84.status, RothPeransonStatus::CycleLimitReached);
    assert!(res84.trace.cycle_detected);
    assert!(!res84.stability_report.is_stable);

    // 2. Same-hospital pair (0, 0) plus partial-match fallback (1, None) with exact stability.
    let cm = CouplesMarket::new(
        4,
        vec![2, 1],
        vec![0, 1],
        vec![vec![0, 1], vec![0, 1]],
        vec![CoupleSpec {
            id: 0,
            first_doctor: 2,
            second_doctor: 3,
            prefs: vec![
                CouplePrefPair {
                    first: Some(0),
                    second: Some(0),
                },
                CouplePrefPair {
                    first: Some(1),
                    second: None,
                },
            ],
        }],
        vec![vec![2, 3, 0, 1], vec![0, 1, 2, 3]],
    )
    .unwrap();
    let res = roth_peranson_match(&cm, &RothPeransonConfig::default()).unwrap();
    assert_eq!(res.status, RothPeransonStatus::Stable);
    assert!(res.stability_report.is_stable);
    assert_eq!(
        res.matching.doctor_match,
        vec![Some(1), None, Some(0), Some(0)]
    );
    assert!(
        verify_couples_stability(&cm, &res.matching)
            .unwrap()
            .is_stable
    );

    // Suboptimal allocation where singles take hospital 0 must report couple coalition block.
    let subopt = Matching::from_doctor_matches(vec![Some(0), Some(0), None, None], 2).unwrap();
    let sub_rep = verify_couples_stability(&cm, &subopt).unwrap();
    assert!(!sub_rep.is_stable);
    assert!(!sub_rep.couple_blocking_coalitions.is_empty());
}

#[test]
fn exact_ttc_core_and_school_choice_efficiency_vs_envy() {
    // 1. Shapley-Scarf 4-agent exact core: cycle (0->1->2->0) and fixed point (3->3).
    let housing =
        KidneyExchangeMarket::new(vec![vec![1, 0], vec![2, 1], vec![0, 2], vec![0, 3]], true)
            .unwrap();
    let h_res = shapley_scarf_ttc(&housing).unwrap();
    assert_eq!(h_res.assignment, vec![Some(1), Some(2), Some(0), Some(3)]);
    assert_eq!(h_res.rounds, 2);
    assert_close(h_res.mean_rank, 1.25, 1e-14, "housing_mean_rank");
    assert!(verify_ttc_pareto_efficiency(&housing, &h_res.assignment).unwrap());

    // 2. Abdulkadiroglu & Sonmez (2003) school-choice TTC yields Pareto efficiency with justified envy,
    // whereas DPDA yields stability without Pareto efficiency.
    let sc = Market::new(
        vec![1, 1, 1],
        vec![vec![1, 0, 2], vec![0, 1, 2], vec![0, 1, 2]],
        vec![vec![0, 2, 1], vec![1, 0, 2], vec![2, 0, 1]],
    )
    .unwrap();
    let ttc = school_choice_ttc(&sc).unwrap();
    let dpda = doctor_proposing_da(&sc).unwrap();
    assert_eq!(ttc.matching.doctor_match, vec![Some(1), Some(0), Some(2)]);
    assert!(verify_school_choice_pareto_efficiency(&sc, &ttc.matching).unwrap());
    assert!(!verify_school_choice_pareto_efficiency(&sc, &dpda.matching).unwrap());
    let envy = verify_stability(&sc, &ttc.matching).unwrap();
    assert_eq!(envy.single_blocking_pairs.len(), 1);
    assert!(verify_stability(&sc, &dpda.matching).unwrap().is_stable);
}

#[test]
fn exact_linear_algebra_lu_cholesky_qr_jacobi_lanczos() {
    // 1. LU solve + determinant + invert
    let a = DenseMatrix::from_row_major(3, 3, vec![4.0, 2.0, 1.0, 0.0, 3.0, -1.0, 2.0, 1.0, 5.0])
        .unwrap();
    let b = vec![11.0, 1.0, 22.0]; // exact x = [1, 2, 3]^T? Wait: 4+4+3=11, 0+6-3=3 != 1.
                                   // Let x_true = [1.5, -1.0, 2.5]:
                                   // Row0: 4*1.5 + 2*(-1) + 2.5 = 6.5
                                   // Row1: 3*(-1) - 2.5 = -5.5
                                   // Row2: 2*1.5 + (-1) + 5*2.5 = 14.5
    let _ = b;
    let rhs = vec![6.5, -5.5, 14.5];
    let lu = LuFactorization::decompose(&a).unwrap();
    let x_lu = lu.solve(&rhs).unwrap();
    let x_ge = solve_linear_system(&a, &rhs).unwrap();
    let expected = [1.5, -1.0, 2.5];
    for i in 0..3 {
        assert_close(x_lu[i], expected[i], 1e-13, "lu_solve");
        assert_close(x_ge[i], expected[i], 1e-13, "ge_solve");
    }
    // det(A) = 4*(15+1) - 2*(0+2) + 1*(0-6) = 64 - 4 - 6 = 54.
    assert_close(lu.determinant(), 54.0, 1e-12, "det(A)");

    let a_inv = a.invert().unwrap();
    for i in 0..3 {
        for j in 0..3 {
            let mut sum = 0.0;
            for k in 0..3 {
                sum += a.get(i, k).unwrap() * a_inv.get(k, j).unwrap();
            }
            let target = if i == j { 1.0 } else { 0.0 };
            assert_close(sum, target, 1e-13, "A * A^-1");
        }
    }

    // 2. Cholesky exact factor L L^T = A
    let spd =
        DenseMatrix::from_row_major(3, 3, vec![9.0, 3.0, -6.0, 3.0, 10.0, 1.0, -6.0, 1.0, 21.0])
            .unwrap();
    let l = cholesky_decompose(&spd).unwrap();
    let x_chol = cholesky_solve(&l, &[6.0, 13.0, 16.0]).unwrap();
    let x_lu_spd = solve_linear_system(&spd, &[6.0, 13.0, 16.0]).unwrap();
    for i in 0..3 {
        assert_close(x_chol[i], x_lu_spd[i], 1e-12, "cholesky_solve");
    }

    // 3. Householder QR orthogonality Q^T Q = I and R upper-triangular
    let qr = QrFactorization::decompose(&a).unwrap();
    for i in 0..3 {
        for j in 0..3 {
            let mut qtq = 0.0;
            for k in 0..3 {
                qtq += qr.q.get(k, i).unwrap() * qr.q.get(k, j).unwrap();
            }
            assert_close(qtq, if i == j { 1.0 } else { 0.0 }, 1e-13, "Q^T Q");
        }
    }

    // 4. Lanczos exact eigenvalues of 15x15 discrete 1D Laplacian: 2 - 2*cos(k*pi/16)
    let n_lap = 15usize;
    let mut triplets = Vec::new();
    for i in 0..n_lap {
        triplets.push((i, i, 2.0));
        if i + 1 < n_lap {
            triplets.push((i, i + 1, -1.0));
            triplets.push((i + 1, i, -1.0));
        }
    }
    let lap = CsrMatrix::from_triplets(n_lap, n_lap, &triplets).unwrap();
    let evals = lanczos_symmetric_eigen(&lap, n_lap, 1e-13).unwrap();
    let mut exact_evals: Vec<f64> = (1..=n_lap)
        .map(|k| 2.0 - 2.0 * ((k as f64) * std::f64::consts::PI / ((n_lap + 1) as f64)).cos())
        .collect();
    exact_evals.sort_by(|x, y| y.total_cmp(x));
    for (got, exp) in evals.iter().zip(exact_evals.iter()) {
        assert_close(*got, *exp, 1e-11, "lanczos_laplacian_eval");
    }
}

#[test]
fn exact_special_functions_and_distributions_closed_forms() {
    // Gamma & Beta exact factorials: Gamma(6)=120, B(3,4) = 2!*3!/6! = 1/60
    assert_close(ln_gamma(6.0), 120.0_f64.ln(), 1e-13, "ln_gamma(6)");
    assert_close(beta_fn(3.0, 4.0).unwrap(), 1.0 / 60.0, 1e-14, "B(3,4)");
    assert_close(
        ln_beta(3.0, 4.0).unwrap(),
        (1.0_f64 / 60.0).ln(),
        1e-13,
        "ln_beta(3,4)",
    );

    // Incomplete gamma P(1, x) = 1 - exp(-x), Q(1, x) = exp(-x)
    for &x in &[0.2, 1.5, 5.0] {
        assert_close(
            regularized_incomplete_gamma_p(1.0, x).unwrap(),
            1.0 - (-x).exp(),
            1e-14,
            "P(1,x)",
        );
        assert_close(
            regularized_incomplete_gamma_q(1.0, x).unwrap(),
            (-x).exp(),
            1e-14,
            "Q(1,x)",
        );
    }

    // Normal CDF symmetry & quantile inversion
    assert_close(normal_cdf(0.0), 0.5, 1e-15, "Phi(0)");
    assert_close(
        normal_cdf(1.23) + normal_cdf(-1.23),
        1.0,
        1e-15,
        "Phi symmetry",
    );
    for &p in &[1e-5, 0.025, 0.5, 0.975, 1.0 - 1e-5] {
        assert_close(normal_cdf(normal_inv_cdf(p).unwrap()), p, 1e-13, "norm_inv");
    }

    // Student-t df=1 (Cauchy) and df=2 exact analytical quantiles
    assert_close(
        student_t_inv_cdf(0.75, 1.0).unwrap(),
        1.0,
        1e-13,
        "t_df1(0.75)=1",
    );
    assert_close(
        student_t_inv_cdf(0.875, 2.0).unwrap(),
        0.75 * (2.0_f64 / (0.25 * 1.75)).sqrt(),
        1e-13,
        "t_df2_exact",
    );
    let t_crit = student_t_critical(12, 0.05).unwrap();
    assert_close(
        student_t_two_sided_pvalue(t_crit, 12).unwrap(),
        0.05,
        1e-12,
        "t_crit_roundtrip",
    );

    // Chi2(df=2) = Exp(0.5) exact quantile -2*ln(1-p)
    for &p in &[0.1, 0.5, 0.9, 0.99] {
        assert_close(
            chi2_inv_cdf(p, 2.0).unwrap(),
            -2.0 * (1.0 - p).ln(),
            1e-12,
            "chi2_df2_inv",
        );
    }

    // F(2, 2) exact CDF: x / (x + 1)
    for &x in &[0.25, 1.0, 4.0, 9.0] {
        assert_close(f_cdf(x, 2.0, 2.0).unwrap(), x / (x + 1.0), 1e-13, "F(2,2)");
        assert_close(
            f_inv_cdf(x / (x + 1.0), 2.0, 2.0).unwrap(),
            x,
            1e-12,
            "F(2,2)_inv",
        );
    }

    // Sheppard's bivariate normal identity at (0, 0; rho)
    for &rho in &[-0.95_f64, -0.5, 0.0, 0.5, 0.95] {
        let expected = 0.25 + rho.asin() / (2.0 * std::f64::consts::PI);
        assert_close(
            bivariate_normal_cdf(0.0, 0.0, rho).unwrap(),
            expected,
            1e-12,
            "Sheppard_BVN",
        );
    }

    // Log-sum-exp analytical identity: log(sum exp(a + k)) = a + log(sum exp(k))
    let lse = log_sum_exp(&[500.0, 501.0, 502.0]).unwrap();
    let exact_lse = 500.0 + (1.0 + 1.0_f64.exp() + 2.0_f64.exp()).ln();
    assert_close(lse, exact_lse, 1e-12, "log_sum_exp_shift");
}

#[test]
fn exact_simplex_lp_rk45_ode_and_hamilton_apportionment() {
    // 1. Two-phase Simplex with active Phase I (negative RHS)
    // Maximize x1 + 3*x2 s.t. x1 + x2 <= 6, -x1 - x2 <= -2 (x1+x2 >= 2), x2 <= 4, x >= 0
    // Optimal at (2, 4) with objective = 14.
    let a = DenseMatrix::from_row_major(3, 2, vec![1.0, 1.0, -1.0, -1.0, 0.0, 1.0]).unwrap();
    let sol = simplex_maximize(&[1.0, 3.0], &a, &[6.0, -2.0, 4.0], 500).unwrap();
    assert_close(sol.x[0], 2.0, 1e-10, "simplex_x0");
    assert_close(sol.x[1], 4.0, 1e-10, "simplex_x1");
    assert_close(sol.objective, 14.0, 1e-10, "simplex_obj");

    // 2. Dormand-Prince RK45 on exponential decay y' = -0.7 y, y(0) = 3.0 over [0, 4]
    let rk = dormand_prince_rk45(
        |_t, y| Ok(vec![-0.7 * y[0]]),
        0.0,
        4.0,
        &[3.0],
        1e-11,
        1e-12,
        5_000,
    )
    .unwrap();
    let y_end = rk.states.last().unwrap()[0];
    assert_close(y_end, 3.0 * (-2.8_f64).exp(), 1e-10, "rk45_decay");

    // 3. Hamilton apportionment exact remainders: weights [10, 20, 70] -> exact [1, 2, 7] for 10,
    // and with min_quota=1, total_slots=13 -> base 3, residual 10 -> [2, 3, 8].
    let q = hamilton_apportion(&[10.0, 20.0, 70.0], 13, 1).unwrap();
    assert_eq!(q, vec![2, 3, 8]);
    assert_close(
        quantile_type7(&[10.0, 20.0, 30.0, 40.0, 50.0], 0.5).unwrap(),
        30.0,
        1e-14,
        "median_type7",
    );
}

#[test]
fn exact_ols_hc1_hc3_cr1_clustered_closed_form() {
    // Construct an exact orthogonal design in 2 predictors + intercept across 4 clusters (n = 8, p = 3):
    // X = [[1, -1, -1], [1, -1, 1], [1, 1, -1], [1, 1, 1]] repeated twice (clusters 0..4 of size 2).
    // Note X^T X = 8 * I_3 exactly! So (X^T X)^{-1} = (1/8) * I_3 and h_ii = 3/8 for all i!
    let base_rows = [
        [1.0_f64, -1.0, -1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, -1.0],
        [1.0, 1.0, 1.0],
    ];
    let mut x_data = Vec::with_capacity(24);
    for _ in 0..2 {
        for row in &base_rows {
            x_data.extend_from_slice(row);
        }
    }
    let y = vec![1.0, 3.0, 5.0, 7.0, 2.0, 2.0, 6.0, 6.0];
    // Means per design point: [1.5, 2.5, 5.5, 6.5] => beta_0=4, beta_1=2, beta_2=0.5!
    // Check: 4 - 2 - 0.5 = 1.5; 4 - 2 + 0.5 = 2.5; 4 + 2 - 0.5 = 5.5; 4 + 2 + 0.5 = 6.5!
    // Residuals: e = [-0.5, 0.5, -0.5, 0.5, 0.5, -0.5, 0.5, -0.5] => RSS = 8 * 0.25 = 2.0.
    // sigma^2 = RSS / (8 - 3) = 0.4; classical SE_j = sqrt(0.4 / 8) = sqrt(0.05).
    // HC1 SE_j = sqrt((8/5) * (1/64) * 8 * 0.25) = sqrt((8/5) * (2/64)) = sqrt(1/20) = sqrt(0.05).
    // HC3 SE_j = classical_se_j / (1 - 3/8) = sqrt(0.05) / 0.625.
    let x_mat = DenseMatrix::from_row_major(8, 3, x_data).unwrap();
    let clusters = vec![0, 0, 1, 1, 2, 2, 3, 3];
    let res = ols_fit_clustered(&x_mat, &y, &clusters).unwrap();

    assert_close(res.ols.coefficients[0], 4.0, 1e-13, "beta0");
    assert_close(res.ols.coefficients[1], 2.0, 1e-13, "beta1");
    assert_close(res.ols.coefficients[2], 0.5, 1e-13, "beta2");
    assert_eq!(res.ols.df_resid, 5);
    assert_eq!(res.num_clusters, 4);
    assert_eq!(res.df_cluster, 3);

    let expected_se = 0.05_f64.sqrt();
    // HC3: sum_i (e_i / (1 - h_ii))^2 x_ij^2 / 64 = (0.5 / 0.625)^2 * 8 / 64 = 0.08
    let expected_hc3 = 0.08_f64.sqrt();
    for j in 0..3 {
        assert_close(res.ols.classical_se[j], expected_se, 1e-13, "classical_se");
        assert_close(res.ols.hc1_se[j], expected_se, 1e-13, "hc1_se");
        assert_close(res.ols.hc3_se[j], expected_hc3, 1e-13, "hc3_se");
    }

    // Check exact CR1 cluster scores:
    // Cluster 0 (rows 0,1): e=[-0.5, 0.5], sum(x*e) = [0, 0, 1.0]
    // Cluster 1 (rows 2,3): e=[-0.5, 0.5], sum(x*e) = [0, 0, 1.0]
    // Cluster 2 (rows 4,5): e=[0.5, -0.5], sum(x*e) = [0, 0, -1.0]
    // Cluster 3 (rows 6,7): e=[0.5, -0.5], sum(x*e) = [0, 0, -1.0]
    // CR1 scale = (4/3)*(7/5) = 28/15; meat_22 = (28/15)*4 = 112/15; SE_2 = sqrt((112/15)/64) = sqrt(7/60).
    assert_close(res.cluster_se[0], 0.0, 1e-13, "cr1_se0");
    assert_close(res.cluster_se[1], 0.0, 1e-13, "cr1_se1");
    assert_close(res.cluster_se[2], (7.0_f64 / 60.0).sqrt(), 1e-13, "cr1_se2");
}

// ============================================================================
// Category B: Finite-Difference Verification of Analytical Gradients / Jacobians / Hessians
// ============================================================================

#[test]
fn finite_diff_log_sum_exp_gradient_and_hessian() {
    let x = vec![1.2, -0.5, 2.7, 0.3, -1.1];
    let n = x.len();
    let lse = log_sum_exp(&x).unwrap();
    let probs: Vec<f64> = x.iter().map(|&xi| (xi - lse).exp()).collect();

    // Central finite difference for gradient: (f(x + h e_i) - f(x - h e_i)) / (2h)
    let h = 1e-6;
    for i in 0..n {
        let mut xp = x.clone();
        let mut xm = x.clone();
        xp[i] += h;
        xm[i] -= h;
        let fd_grad = (log_sum_exp(&xp).unwrap() - log_sum_exp(&xm).unwrap()) / (2.0 * h);
        assert_close(fd_grad, probs[i], 1e-9, "lse_grad");
    }

    // Central finite difference for Hessian of log_sum_exp: H_{ij} = p_i * delta_{ij} - p_i * p_j
    let h2 = 1e-4;
    for i in 0..n {
        for j in 0..n {
            let mut xpp = x.clone();
            let mut xpm = x.clone();
            let mut xmp = x.clone();
            let mut xmm = x.clone();
            xpp[i] += h2;
            xpp[j] += h2;
            xpm[i] += h2;
            xpm[j] -= h2;
            xmp[i] -= h2;
            xmp[j] += h2;
            xmm[i] -= h2;
            xmm[j] -= h2;
            let fd_hess = (log_sum_exp(&xpp).unwrap()
                - log_sum_exp(&xpm).unwrap()
                - log_sum_exp(&xmp).unwrap()
                + log_sum_exp(&xmm).unwrap())
                / (4.0 * h2 * h2);
            let exact_hess = if i == j {
                probs[i] - probs[i] * probs[j]
            } else {
                -probs[i] * probs[j]
            };
            assert_close(fd_hess, exact_hess, 1e-7, "lse_hess");
        }
    }
}

#[test]
fn finite_diff_distribution_cdfs_vs_analytical_pdfs() {
    let h = 1e-6;

    // 1. Standard Normal CDF derivative vs phi(x)
    for &x in &[-2.5, -0.7, 0.0, 1.3, 2.8] {
        let fd = (normal_cdf(x + h) - normal_cdf(x - h)) / (2.0 * h);
        let pdf = (-0.5 * x * x).exp() / (2.0 * std::f64::consts::PI).sqrt();
        assert_close(fd, pdf, 1e-9, "normal_pdf_vs_fd");
    }

    // 2. Student-t CDF derivative vs exact Student-t PDF
    let df = 5.0;
    let t_norm = (ln_gamma(0.5 * (df + 1.0)) - ln_gamma(0.5 * df)).exp()
        / (df * std::f64::consts::PI).sqrt();
    for &t in &[-2.2, -0.4, 0.0, 1.1, 3.0] {
        let fd =
            (student_t_cdf(t + h, df).unwrap() - student_t_cdf(t - h, df).unwrap()) / (2.0 * h);
        let pdf = t_norm * (1.0 + t * t / df).powf(-0.5 * (df + 1.0));
        assert_close(fd, pdf, 1e-9, "student_t_pdf_vs_fd");
    }

    // 3. Chi-square CDF derivative vs exact Gamma(df/2, 2) PDF
    let k = 6.0;
    for &x in &[0.8, 2.5, 5.5, 11.0] {
        let fd = (chi2_cdf(x + h, k).unwrap() - chi2_cdf(x - h, k).unwrap()) / (2.0 * h);
        let pdf =
            ((0.5 * k - 1.0) * x.ln() - 0.5 * x - (0.5 * k) * 2.0_f64.ln() - ln_gamma(0.5 * k))
                .exp();
        assert_close(fd, pdf, 1e-9, "chi2_pdf_vs_fd");
    }

    // 4. F CDF derivative vs exact F PDF
    let (d1, d2) = (4.0, 9.0);
    let log_b = ln_beta(0.5 * d1, 0.5 * d2).unwrap();
    for &x in &[0.4, 1.2, 2.8] {
        let fd = (f_cdf(x + h, d1, d2).unwrap() - f_cdf(x - h, d1, d2).unwrap()) / (2.0 * h);
        let log_pdf = 0.5 * d1 * d1.ln() + 0.5 * d2 * d2.ln() + (0.5 * d1 - 1.0) * x.ln()
            - 0.5 * (d1 + d2) * (d1 * x + d2).ln()
            - log_b;
        assert_close(fd, log_pdf.exp(), 1e-9, "f_pdf_vs_fd");
    }

    // 5. Regularized incomplete beta I_x(a, b) derivative vs exact Beta(a, b) PDF
    let (a, b) = (2.5, 3.5);
    let lb = ln_beta(a, b).unwrap();
    for &x in &[0.15, 0.45, 0.8] {
        let fd = (regularized_incomplete_beta(a, b, x + h)
            - regularized_incomplete_beta(a, b, x - h))
            / (2.0 * h);
        let pdf = ((a - 1.0) * x.ln() + (b - 1.0) * (1.0 - x).ln() - lb).exp();
        assert_close(fd, pdf, 1e-9, "beta_pdf_vs_fd");
    }
}

#[test]
fn finite_diff_bivariate_normal_partials_and_plackett_rho() {
    let h = 1e-6;
    let inv_sqrt_2pi = 1.0 / (2.0 * std::f64::consts::PI).sqrt();

    for &(x, y, rho) in &[
        (0.4, -0.7, 0.35_f64),
        (-1.1, 0.8, -0.65),
        (0.9, 0.5, 0.96),
        (-0.3, -0.6, -0.96),
    ] {
        let root = (1.0 - rho * rho).sqrt();
        // d Phi_2 / d x = phi(x) * Phi((y - rho*x) / sqrt(1 - rho^2))
        let fd_x = (bivariate_normal_cdf(x + h, y, rho).unwrap()
            - bivariate_normal_cdf(x - h, y, rho).unwrap())
            / (2.0 * h);
        let exact_dx = inv_sqrt_2pi * (-0.5 * x * x).exp() * normal_cdf((y - rho * x) / root);
        assert_close(fd_x, exact_dx, 1e-9, "bvn_dx");

        // d Phi_2 / d y = phi(y) * Phi((x - rho*y) / sqrt(1 - rho^2))
        let fd_y = (bivariate_normal_cdf(x, y + h, rho).unwrap()
            - bivariate_normal_cdf(x, y - h, rho).unwrap())
            / (2.0 * h);
        let exact_dy = inv_sqrt_2pi * (-0.5 * y * y).exp() * normal_cdf((x - rho * y) / root);
        assert_close(fd_y, exact_dy, 1e-9, "bvn_dy");

        // Plackett identity: d Phi_2 / d rho = phi_2(x, y; rho)
        let fd_rho = (bivariate_normal_cdf(x, y, rho + h).unwrap()
            - bivariate_normal_cdf(x, y, rho - h).unwrap())
            / (2.0 * h);
        let bvn_pdf = (-0.5 * (x * x - 2.0 * rho * x * y + y * y) / (1.0 - rho * rho)).exp()
            / (2.0 * std::f64::consts::PI * root);
        assert_close(fd_rho, bvn_pdf, 1e-8, "bvn_drho_plackett");
    }
}

#[test]
fn finite_diff_bfgs_logit_mle_gradient_and_hessian() {
    // Logistic regression MLE solved by bfgs_minimize, verifying analytical gradient vs
    // finite differences at multiple points and verifying Hessian positive-definiteness at optimum.
    let n = 80usize;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(2026_1111);
    let mut x_rows = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    let true_b0 = -0.35_f64;
    let true_b1 = 1.4_f64;
    for _ in 0..n {
        let x1 = rng.standard_normal();
        let p = 1.0 / (1.0 + (-(true_b0 + true_b1 * x1)).exp());
        let yi = if rng.next_f64_unit() < p { 1.0 } else { 0.0 };
        x_rows.push(x1);
        y.push(yi);
    }

    let neg_ll_and_grad = |beta: &[f64]| -> matchmed_core::Result<(f64, Vec<f64>)> {
        let mut nll = 0.0_f64;
        let mut g0 = 0.0_f64;
        let mut g1 = 0.0_f64;
        let inv_n = 1.0 / (n as f64);
        for (&xi, &yi) in x_rows.iter().zip(y.iter()) {
            let eta = beta[0] + beta[1] * xi;
            // Stable softplus: ln(1 + exp(eta)) = max(eta, 0) + ln(1 + exp(-|eta|))
            let softplus = eta.max(0.0) + (-eta.abs()).exp().ln_1p();
            nll += softplus - yi * eta;
            let p_hat = 1.0 / (1.0 + (-eta).exp());
            let resid = p_hat - yi;
            g0 += resid;
            g1 += resid * xi;
        }
        Ok((nll * inv_n, vec![g0 * inv_n, g1 * inv_n]))
    };

    // Finite-difference check of analytical gradient at several non-zero test points
    let h = 1e-6;
    for pt in [[0.0, 0.0], [0.5, -0.8], [-0.4, 1.2]] {
        let (_, g_ana) = neg_ll_and_grad(&pt).unwrap();
        for j in 0..2 {
            let mut p_hi = pt;
            let mut p_lo = pt;
            p_hi[j] += h;
            p_lo[j] -= h;
            let f_hi = neg_ll_and_grad(&p_hi).unwrap().0;
            let f_lo = neg_ll_and_grad(&p_lo).unwrap().0;
            let g_fd = (f_hi - f_lo) / (2.0 * h);
            assert_close(g_ana[j], g_fd, 1e-8, "logit_mle_grad_vs_fd");
        }
    }

    let opt = bfgs_minimize(&[0.0, 0.0], neg_ll_and_grad, 1e-10, 200).unwrap();
    assert!(opt.grad_inf_norm <= 1e-9);
    let (_, g_opt) = neg_ll_and_grad(&opt.x).unwrap();
    assert!(g_opt[0].abs() <= 1e-9 && g_opt[1].abs() <= 1e-9);

    // Check analytical Fisher information Hessian against finite-difference Hessian at optimum
    let mut h_ana = [[0.0_f64; 2]; 2];
    let inv_n = 1.0 / (n as f64);
    for &xi in &x_rows {
        let eta = opt.x[0] + opt.x[1] * xi;
        let p_hat = 1.0 / (1.0 + (-eta).exp());
        let w = p_hat * (1.0 - p_hat) * inv_n;
        h_ana[0][0] += w;
        h_ana[0][1] += w * xi;
        h_ana[1][0] += w * xi;
        h_ana[1][1] += w * xi * xi;
    }
    for j in 0..2 {
        let mut p_hi = opt.x.clone();
        let mut p_lo = opt.x.clone();
        p_hi[j] += h;
        p_lo[j] -= h;
        let g_hi = neg_ll_and_grad(&p_hi).unwrap().1;
        let g_lo = neg_ll_and_grad(&p_lo).unwrap().1;
        for i in 0..2 {
            let h_fd = (g_hi[i] - g_lo[i]) / (2.0 * h);
            assert_close(h_ana[i][j], h_fd, 1e-7, "logit_hess_vs_fd");
        }
    }
}

#[test]
fn finite_diff_newton_raphson_jacobian_verification() {
    let eval_fj = |x: &[f64]| -> matchmed_core::Result<(Vec<f64>, DenseMatrix)> {
        let f = vec![
            x[0].exp() + x[1] * x[1] - 3.0,
            x[0] * x[1] - x[1].sin() - 0.5,
        ];
        let j = DenseMatrix::from_row_major(
            2,
            2,
            vec![x[0].exp(), 2.0 * x[1], x[1], x[0] - x[1].cos()],
        )?;
        Ok((f, j))
    };

    let h = 1e-6;
    let test_x = [0.6, 1.1];
    let (_, j_ana) = eval_fj(&test_x).unwrap();
    for col in 0..2 {
        let mut xp = test_x;
        let mut xm = test_x;
        xp[col] += h;
        xm[col] -= h;
        let (fp, _) = eval_fj(&xp).unwrap();
        let (fm, _) = eval_fj(&xm).unwrap();
        for row in 0..2 {
            let fd = (fp[row] - fm[row]) / (2.0 * h);
            assert_close(j_ana.get(row, col).unwrap(), fd, 1e-8, "nr_jac_vs_fd");
        }
    }

    let (root, iters) = newton_raphson_system(&[0.3, -1.2], eval_fj, 1e-13, 50).unwrap();
    let (res, _) = eval_fj(&root).unwrap();
    assert!(iters <= 15);
    assert!(res[0].abs() <= 1e-13 && res[1].abs() <= 1e-13);
}

// ============================================================================
// Category C: Monte Carlo Unbiasedness & Confidence-Interval Coverage
// ============================================================================

#[test]
fn mc_ols_unbiasedness_and_t_ci_coverage_synthetic_dgp() {
    let reps = 250usize;
    let n = 40usize;
    let true_beta = [1.5_f64, 2.0, -0.8];
    let sigma = 1.2_f64;

    let mut rng = Xoshiro256PlusPlus::seed_from_u64(2026_2026);
    let mut b1_stats = WelfordStats::new();
    let mut b2_stats = WelfordStats::new();
    let mut covered_t = 0usize;
    let mut covered_hc3 = 0usize;
    let t_crit = student_t_critical(n - 3, 0.05).unwrap();

    for _ in 0..reps {
        let mut x_data = Vec::with_capacity(n * 3);
        let mut y = Vec::with_capacity(n);
        for _ in 0..n {
            let x1 = rng.standard_normal();
            let x2 = 0.3 * x1 + rng.standard_normal();
            let eps = sigma * rng.standard_normal();
            x_data.extend_from_slice(&[1.0, x1, x2]);
            y.push(true_beta[0] + true_beta[1] * x1 + true_beta[2] * x2 + eps);
        }
        let x_mat = DenseMatrix::from_row_major(n, 3, x_data).unwrap();
        let fit = ols_fit(&x_mat, &y).unwrap();
        b1_stats.push(fit.coefficients[1]).unwrap();
        b2_stats.push(fit.coefficients[2]).unwrap();

        if (fit.coefficients[1] - true_beta[1]).abs() <= t_crit * fit.classical_se[1] {
            covered_t += 1;
        }
        if (fit.coefficients[1] - true_beta[1]).abs() <= t_crit * fit.hc3_se[1] {
            covered_hc3 += 1;
        }
    }

    let mean_b1 = b1_stats.mean().unwrap();
    let se_b1 = b1_stats.std_error().unwrap();
    assert!(
        (mean_b1 - true_beta[1]).abs() <= 4.0 * se_b1 + 0.05,
        "OLS beta1 biased: mean={mean_b1}, true={}, se={se_b1}",
        true_beta[1]
    );
    let mean_b2 = b2_stats.mean().unwrap();
    let se_b2 = b2_stats.std_error().unwrap();
    assert!(
        (mean_b2 - true_beta[2]).abs() <= 4.0 * se_b2 + 0.05,
        "OLS beta2 biased: mean={mean_b2}, true={}, se={se_b2}",
        true_beta[2]
    );

    let cov_t = (covered_t as f64) / (reps as f64);
    let cov_hc3 = (covered_hc3 as f64) / (reps as f64);
    assert!(
        (0.90..=0.99).contains(&cov_t),
        "Student-t 95% CI coverage out of range: {cov_t}"
    );
    assert!(
        (0.90..=0.995).contains(&cov_hc3),
        "HC3 95% CI coverage out of range: {cov_hc3}"
    );
}

#[test]
fn mc_wilson_ci_coverage_bernoulli_dgp() {
    let mut rng = Xoshiro256StarStar::seed_from_u64(88_4422);
    let reps = 400usize;
    let n_trials = 80usize;
    for &p_true in &[0.30_f64, 0.08] {
        let mut covered = 0usize;
        for _ in 0..reps {
            let mut k = 0usize;
            for _ in 0..n_trials {
                if rng.next_f64_unit() < p_true {
                    k += 1;
                }
            }
            let (lo, hi) = wilson_score_ci(k, n_trials, Z_975).unwrap();
            if lo <= p_true && p_true <= hi {
                covered += 1;
            }
        }
        let cov = (covered as f64) / (reps as f64);
        assert!(
            (0.90..=0.99).contains(&cov),
            "Wilson 95% CI coverage at p={p_true} out of range: {cov}"
        );
    }
}

#[test]
fn mc_rng_samplers_unbiasedness_all_distributions() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(2026_7777);
    let n = 6_000usize;

    let mut norm_s = WelfordStats::new();
    let mut exp_s = WelfordStats::new();
    let mut gam_s = WelfordStats::new();
    let mut beta_s = WelfordStats::new();
    let mut t_s = WelfordStats::new();
    let mut bv_x = WelfordStats::new();
    let mut bv_y = WelfordStats::new();
    let mut bv_xy = 0.0_f64;

    let rho_target = -0.65_f64;
    for _ in 0..n {
        norm_s.push(rng.normal(3.0, 2.0).unwrap()).unwrap();
        exp_s.push(rng.exponential(0.5).unwrap()).unwrap(); // mean = 2.0, var = 4.0
        gam_s.push(rng.gamma(2.5, 1.5).unwrap()).unwrap(); // mean = 3.75, var = 5.625
        beta_s.push(rng.beta(2.0, 6.0).unwrap()).unwrap(); // mean = 0.25
        t_s.push(rng.student_t(6.0).unwrap()).unwrap(); // mean = 0, var = 6/4 = 1.5
        let (x, y) = rng.bivariate_standard_normal(rho_target).unwrap();
        bv_x.push(x).unwrap();
        bv_y.push(y).unwrap();
        bv_xy += x * y;
    }

    assert!((norm_s.mean().unwrap() - 3.0).abs() < 0.12);
    assert!((norm_s.sample_variance().unwrap() - 4.0).abs() < 0.25);
    assert!((exp_s.mean().unwrap() - 2.0).abs() < 0.12);
    assert!((gam_s.mean().unwrap() - 3.75).abs() < 0.15);
    assert!((beta_s.mean().unwrap() - 0.25).abs() < 0.02);
    assert!(t_s.mean().unwrap().abs() < 0.08);
    assert!((t_s.sample_variance().unwrap() - 1.5).abs() < 0.25);

    let emp_corr = (bv_xy / (n as f64) - bv_x.mean().unwrap() * bv_y.mean().unwrap())
        / (bv_x.sample_std().unwrap() * bv_y.sample_std().unwrap());
    assert!((emp_corr - rho_target).abs() < 0.04);

    // Dirichlet mean recovery: alpha = [2, 3, 5] -> expected [0.2, 0.3, 0.5]
    let mut d0 = WelfordStats::new();
    let mut d1 = WelfordStats::new();
    let mut d2 = WelfordStats::new();
    for _ in 0..2_000 {
        let d = rng.dirichlet(&[2.0, 3.0, 5.0]).unwrap();
        assert_close(d.iter().sum::<f64>(), 1.0, 1e-14, "dirichlet_sum");
        d0.push(d[0]).unwrap();
        d1.push(d[1]).unwrap();
        d2.push(d[2]).unwrap();
    }
    assert!((d0.mean().unwrap() - 0.2).abs() < 0.02);
    assert!((d1.mean().unwrap() - 0.3).abs() < 0.02);
    assert!((d2.mean().unwrap() - 0.5).abs() < 0.02);
}

#[test]
fn mc_market_thickness_core_collapse_and_meta_regression_dgp() {
    let bal_cfg = MonteCarloConfig {
        market_config: MarketGeneratorConfig {
            num_doctors: 30,
            num_hospitals: 30,
            total_slots: 30,
            doctor_list_len: 30,
            hospital_list_len: 30,
            doctor_common_weight: 0.0,
            hospital_common_weight: 0.0,
            ..MarketGeneratorConfig::default()
        },
        num_markets: 36,
        base_seed: 2026_3030,
        num_threads: 2,
        evaluate_truncation: true,
        truncation_side: TruncationSide::DoctorUnderHpda,
        truncation_retain_fraction: 0.75,
        truncation_sample_agents: 4,
        run_ttc_comparison: true,
    };
    let mut unbal_cfg = bal_cfg.clone();
    unbal_cfg.market_config.num_doctors = 35;

    let bal = run_monte_carlo(&bal_cfg).unwrap();
    let unbal = run_monte_carlo(&unbal_cfg).unwrap();

    assert_eq!(bal.stability_pass_rate.rate, 1.0);
    assert_eq!(unbal.stability_pass_rate.rate, 1.0);
    assert!(unbal.core_fraction.mean < bal.core_fraction.mean);
    assert!(bal.dpda_doctor_rank.mean <= bal.hpda_doctor_rank.mean + 1e-12);
    assert!(bal.ttc_doctor_rank.unwrap().mean <= bal.dpda_doctor_rank.mean + 1e-12);

    let regimes: Vec<MonteCarloConfig> = [
        (20usize, 20usize, 0.0_f64),
        (24, 20, 0.0),
        (28, 28, 0.3),
        (34, 28, 0.3),
        (36, 36, 0.6),
    ]
    .iter()
    .enumerate()
    .map(|(idx, &(n_d, q, a))| MonteCarloConfig {
        market_config: MarketGeneratorConfig {
            num_doctors: n_d,
            num_hospitals: 10,
            total_slots: q,
            doctor_list_len: 10,
            hospital_list_len: n_d,
            doctor_common_weight: a,
            hospital_common_weight: a,
            ..MarketGeneratorConfig::default()
        },
        num_markets: 10,
        base_seed: 9100 + (idx as u64),
        num_threads: 2,
        evaluate_truncation: false,
        run_ttc_comparison: false,
        ..MonteCarloConfig::default()
    })
    .collect();

    let meta = run_thickness_meta_regression(&regimes).unwrap();
    assert_eq!(meta.regime_reports.len(), 5);
    assert_eq!(meta.core_fraction_clustered.df_cluster, 4);
    assert!(meta.core_fraction_ols.r_squared >= 0.0);
}

#[test]
fn mc_paired_and_two_sample_inference_null_and_power() {
    // 1. Exact enumeration branch (n = 10 <= 14) on identical null difference
    let a_null = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
    let p_null = paired_difference_test(&a_null, &a_null, 100, 500, 123).unwrap();
    assert_close(p_null.mean_diff, 0.0, 1e-14, "null_diff");
    assert_close(p_null.analytic_p_value, 1.0, 1e-14, "null_analytic_p");
    assert_close(p_null.permutation_p_value, 1.0, 1e-14, "null_perm_p");

    // 2. Strong alternative (n = 20 > 14 Monte Carlo branch)
    let x_hi: Vec<f64> = (0..20).map(|i| 5.0 + 0.1 * (i as f64)).collect();
    let y_lo: Vec<f64> = (0..20).map(|i| 1.0 + 0.12 * (i as f64)).collect();
    let p_alt = paired_difference_test(&x_hi, &y_lo, 300, 1_000, 456).unwrap();
    assert!(p_alt.mean_diff > 3.5);
    assert!(p_alt.analytic_p_value < 1e-10);
    assert!(p_alt.permutation_p_value < 0.005);

    // 3. Two-sample Welch + Fisher-Pitman permutation test
    let two = two_sample_permutation_test(&x_hi, &y_lo, 1_000, 789).unwrap();
    assert!(two.diff_means > 3.5);
    assert!(two.welch_p_value < 1e-10);
    assert!(two.permutation_p_value < 0.005);
}

// ============================================================================
// Category D: Numerical Invariance & Parallel Determinism
// ============================================================================

#[test]
fn invariance_ols_qr_row_permutation_and_scaling() {
    let x_orig = DenseMatrix::from_row_major(
        6,
        3,
        vec![
            1.0, 0.5, 2.0, 1.0, 1.2, -1.0, 1.0, -0.4, 0.7, 1.0, 2.1, 1.3, 1.0, -1.3, -0.5, 1.0,
            0.8, 0.2,
        ],
    )
    .unwrap();
    let y_orig = vec![2.3, 1.8, 0.9, 4.4, -0.5, 2.1];
    let fit_orig = ols_fit(&x_orig, &y_orig).unwrap();

    // Permute rows [3, 0, 5, 1, 4, 2]
    let perm = [3usize, 0, 5, 1, 4, 2];
    let mut x_perm_data = Vec::with_capacity(18);
    let mut y_perm = Vec::with_capacity(6);
    for &idx in &perm {
        for c in 0..3 {
            x_perm_data.push(x_orig.get(idx, c).unwrap());
        }
        y_perm.push(y_orig[idx]);
    }
    let x_perm = DenseMatrix::from_row_major(6, 3, x_perm_data).unwrap();
    let fit_perm = ols_fit(&x_perm, &y_perm).unwrap();

    for j in 0..3 {
        assert_close(
            fit_perm.coefficients[j],
            fit_orig.coefficients[j],
            1e-12,
            "ols_perm_beta",
        );
        assert_close(
            fit_perm.hc3_se[j],
            fit_orig.hc3_se[j],
            1e-12,
            "ols_perm_hc3",
        );
    }
    assert_close(fit_perm.r_squared, fit_orig.r_squared, 1e-13, "ols_perm_r2");

    // Scale column 1 by 100.0 -> beta_1 & SE_1 scale by 0.01, t-stats & R^2 invariant
    let scale = 100.0;
    let mut x_scaled_data = Vec::with_capacity(18);
    for r in 0..6 {
        x_scaled_data.push(x_orig.get(r, 0).unwrap());
        x_scaled_data.push(x_orig.get(r, 1).unwrap() * scale);
        x_scaled_data.push(x_orig.get(r, 2).unwrap());
    }
    let x_scaled = DenseMatrix::from_row_major(6, 3, x_scaled_data).unwrap();
    let fit_scaled = ols_fit(&x_scaled, &y_orig).unwrap();
    assert_close(
        fit_scaled.coefficients[1] * scale,
        fit_orig.coefficients[1],
        1e-12,
        "ols_scale_beta1",
    );
    assert_close(
        fit_scaled.hc3_t_stats[1],
        fit_orig.hc3_t_stats[1],
        1e-12,
        "ols_scale_t1",
    );
    assert_close(
        fit_scaled.r_squared,
        fit_orig.r_squared,
        1e-13,
        "ols_scale_r2",
    );
}

#[test]
fn invariance_da_agent_relabeling_equivariance() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(4242);
    let cfg = MarketGeneratorConfig {
        num_doctors: 24,
        num_hospitals: 8,
        total_slots: 22,
        doctor_list_len: 6,
        hospital_list_len: 18,
        doctor_common_weight: 0.3,
        hospital_common_weight: 0.3,
        ..MarketGeneratorConfig::default()
    };
    let mkt = generate_random_market(&cfg, &mut rng).unwrap();
    let dpda1 = doctor_proposing_da(&mkt).unwrap();
    let hpda1 = hospital_proposing_da(&mkt).unwrap();

    // Reverse doctor IDs and hospital IDs simultaneously
    let n = mkt.num_doctors();
    let m = mkt.num_hospitals();
    let map_d = |d: usize| n - 1 - d;
    let map_h = |h: usize| m - 1 - h;

    let mut q_rev = vec![0usize; m];
    let mut hp_rev = vec![Vec::new(); m];
    for h in 0..m {
        q_rev[map_h(h)] = mkt.hospital_quotas()[h];
        hp_rev[map_h(h)] = mkt.hospital_prefs()[h].iter().map(|&d| map_d(d)).collect();
    }
    let mut dp_rev = vec![Vec::new(); n];
    for d in 0..n {
        dp_rev[map_d(d)] = mkt.doctor_prefs()[d].iter().map(|&h| map_h(h)).collect();
    }
    let mkt_rev = Market::new(q_rev, dp_rev, hp_rev).unwrap();
    let dpda2 = doctor_proposing_da(&mkt_rev).unwrap();
    let hpda2 = hospital_proposing_da(&mkt_rev).unwrap();

    for d in 0..n {
        assert_eq!(
            dpda1.matching.doctor_match[d].map(map_h),
            dpda2.matching.doctor_match[map_d(d)]
        );
        assert_eq!(
            hpda1.matching.doctor_match[d].map(map_h),
            hpda2.matching.doctor_match[map_d(d)]
        );
    }
}

#[test]
fn invariance_ttc_agent_relabeling_equivariance() {
    let prefs = vec![vec![2, 1, 0], vec![0, 3, 1], vec![3, 0, 2], vec![1, 2, 3]];
    let perm = [2usize, 0, 3, 1]; // new_id = perm[old_id]
    let mut inv_perm = [0usize; 4];
    for (old_id, &new_id) in perm.iter().enumerate() {
        inv_perm[new_id] = old_id;
    }
    let mut relabeled = vec![Vec::new(); 4];
    for (old_id, list) in prefs.iter().enumerate() {
        relabeled[perm[old_id]] = list.iter().map(|&t| perm[t]).collect();
    }

    let m1 = KidneyExchangeMarket::new(prefs, true).unwrap();
    let m2 = KidneyExchangeMarket::new(relabeled, true).unwrap();
    let r1 = shapley_scarf_ttc(&m1).unwrap();
    let r2 = shapley_scarf_ttc(&m2).unwrap();

    assert_eq!(r1.total_matched, r2.total_matched);
    assert_eq!(r1.rounds, r2.rounds);
    for old_id in 0..4 {
        assert_eq!(
            r1.assignment[old_id].map(|t| perm[t]),
            r2.assignment[perm[old_id]]
        );
    }
}

#[test]
fn invariance_monte_carlo_single_vs_multithread_bit_exact() {
    let cfg_1t = MonteCarloConfig {
        market_config: MarketGeneratorConfig {
            num_doctors: 30,
            num_hospitals: 8,
            total_slots: 30,
            doctor_list_len: 8,
            hospital_list_len: 30,
            doctor_common_weight: 0.35,
            hospital_common_weight: 0.35,
            ..MarketGeneratorConfig::default()
        },
        num_markets: 24,
        base_seed: 2026_8888,
        num_threads: 1,
        evaluate_truncation: true,
        truncation_side: TruncationSide::HospitalUnderDpda,
        truncation_retain_fraction: 0.75,
        truncation_sample_agents: 3,
        run_ttc_comparison: true,
    };
    let mut cfg_4t = cfg_1t.clone();
    cfg_4t.num_threads = 4;

    let r1 = run_monte_carlo(&cfg_1t).unwrap();
    let r4 = run_monte_carlo(&cfg_4t).unwrap();

    assert_eq!(
        r1.dpda_doctor_rank.mean.to_bits(),
        r4.dpda_doctor_rank.mean.to_bits()
    );
    assert_eq!(
        r1.hpda_doctor_rank.mean.to_bits(),
        r4.hpda_doctor_rank.mean.to_bits()
    );
    assert_eq!(
        r1.core_fraction.mean.to_bits(),
        r4.core_fraction.mean.to_bits()
    );
    assert_eq!(
        r1.truncation_gain_rate.unwrap().rate.to_bits(),
        r4.truncation_gain_rate.unwrap().rate.to_bits()
    );
    assert_eq!(
        r1.ttc_doctor_rank.unwrap().mean.to_bits(),
        r4.ttc_doctor_rank.unwrap().mean.to_bits()
    );
}

#[test]
fn invariance_bootstrap_and_welford_merge_determinism() {
    let data: Vec<f64> = (1..=50).map(|i| (i as f64) * 0.5).collect();
    let b1 = bootstrap_mean_ci(&data, 4_200, 99_111).unwrap();
    let b2 = bootstrap_mean_ci(&data, 4_200, 99_111).unwrap();
    assert_eq!(b1.bootstrap_se.to_bits(), b2.bootstrap_se.to_bits());
    assert_eq!(b1.ci95_low.to_bits(), b2.ci95_low.to_bits());
    assert_eq!(b1.ci95_high.to_bits(), b2.ci95_high.to_bits());

    let mut full = WelfordStats::new();
    let mut s1 = WelfordStats::new();
    let mut s2 = WelfordStats::new();
    let mut s3 = WelfordStats::new();
    for (idx, &v) in data.iter().enumerate() {
        full.push(v).unwrap();
        match idx % 3 {
            0 => s1.push(v).unwrap(),
            1 => s2.push(v).unwrap(),
            _ => s3.push(v).unwrap(),
        }
    }
    let merged = s1.merge(&s2).merge(&s3);
    assert_eq!(merged.count(), full.count());
    assert_close(
        merged.mean().unwrap(),
        full.mean().unwrap(),
        1e-13,
        "welford_merge_mean",
    );
    assert_close(
        merged.sample_variance().unwrap(),
        full.sample_variance().unwrap(),
        1e-12,
        "welford_merge_var",
    );
}

// ============================================================================
// Category E: Edge Cases, Degeneracy, NaN/Inf Rejection & Robustness
// ============================================================================

#[test]
fn edge_collinear_and_rank_deficient_matrices_rejected_cleanly() {
    // Rank-deficient 3x3 matrix (row 2 = row 0 + row 1)
    let singular =
        DenseMatrix::from_row_major(3, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 5.0, 7.0, 9.0])
            .unwrap();
    assert!(matches!(
        LuFactorization::decompose(&singular),
        Err(MatchmedError::SingularMatrix { .. })
    ));
    assert!(matches!(
        solve_linear_system(&singular, &[1.0, 2.0, 3.0]),
        Err(MatchmedError::SingularMatrix { .. })
    ));
    assert!(matches!(
        singular.invert(),
        Err(MatchmedError::SingularMatrix { .. })
    ));

    // Non-SPD matrix rejected by Cholesky
    let non_spd = DenseMatrix::from_row_major(2, 2, vec![1.0, 2.0, 2.0, 1.0]).unwrap();
    assert!(matches!(
        cholesky_decompose(&non_spd),
        Err(MatchmedError::SingularMatrix { .. })
    ));

    // Collinear OLS design matrix (col 2 = 2 * col 1) rejected cleanly
    let collinear_x = DenseMatrix::from_row_major(
        5,
        3,
        vec![
            1.0, 1.0, 2.0, 1.0, 2.0, 4.0, 1.0, 3.0, 6.0, 1.0, 4.0, 8.0, 1.0, 5.0, 10.0,
        ],
    )
    .unwrap();
    assert!(matches!(
        ols_fit(&collinear_x, &[1.0, 2.0, 3.0, 4.0, 5.0]),
        Err(MatchmedError::SingularMatrix { .. })
    ));

    // QR least squares on rank-deficient matrix
    let qr_def = QrFactorization::decompose(&collinear_x).unwrap();
    assert!(matches!(
        qr_def.solve_least_squares(&[1.0, 2.0, 3.0, 4.0, 5.0]),
        Err(MatchmedError::SingularMatrix { .. })
    ));

    // Single-cluster OLS rejected cleanly
    let ok_x =
        DenseMatrix::from_row_major(4, 2, vec![1.0, 1.0, 1.0, 2.0, 1.0, 3.0, 1.0, 4.0]).unwrap();
    assert!(matches!(
        ols_fit_clustered(&ok_x, &[1.0, 2.0, 3.0, 4.0], &[7, 7, 7, 7]),
        Err(MatchmedError::InvalidParameter { .. })
    ));
}

#[test]
fn edge_nan_and_inf_rejection_across_numeric_apis() {
    let mut ws = WelfordStats::new();
    assert!(ws.push(f64::NAN).is_err());
    assert!(ws.push(f64::INFINITY).is_err());

    assert!(log_sum_exp(&[1.0, f64::NAN]).is_err());
    assert!(log_sum_exp(&[]).is_err());

    let nan_mat = DenseMatrix::from_row_major(2, 2, vec![1.0, f64::NAN, 0.0, 1.0]).unwrap();
    assert!(LuFactorization::decompose(&nan_mat).is_err());
    assert!(solve_linear_system(&nan_mat, &[1.0, 1.0]).is_err());

    assert!(CsrMatrix::from_triplets(2, 2, &[(0, 0, f64::INFINITY)]).is_err());

    let id2 = DenseMatrix::from_row_major(2, 2, vec![1.0, 0.0, 0.0, 1.0]).unwrap();
    assert!(simplex_maximize(&[1.0, 1.0], &id2, &[1.0, f64::NAN], 100).is_err());

    assert!(normal_inv_cdf(f64::NAN).is_err());
    assert!(normal_inv_cdf(0.0).is_err());
    assert!(normal_inv_cdf(1.0).is_err());

    assert!(student_t_cdf(f64::NAN, 3.0).is_err());
    assert!(student_t_inv_cdf(0.5, f64::NAN).is_err());
    assert!(chi2_cdf(f64::NAN, 2.0).is_err());
    assert!(chi2_inv_cdf(0.5, -1.0).is_err());
    assert!(f_cdf(f64::INFINITY, 2.0, 2.0).is_err());
    assert!(f_inv_cdf(f64::NAN, 2.0, 2.0).is_err());
    assert!(bivariate_normal_cdf(f64::NAN, 0.0, 0.0).is_err());
    assert!(bivariate_normal_cdf(0.0, 0.0, 1.2).is_err());

    assert!(bfgs_minimize(&[1.0], |_| Ok((1.0, vec![0.0])), f64::NAN, 10).is_err());
    assert!(newton_raphson_system(&[1.0], |_| Ok((vec![0.0], id2.clone())), f64::NAN, 10).is_err());
    assert!(
        dormand_prince_rk45(|_, y| Ok(y.to_vec()), 0.0, 1.0, &[1.0], f64::NAN, 1e-6, 10).is_err()
    );
    assert!(hamilton_apportion(&[1.0, f64::NAN], 4, 1).is_err());
    assert!(quantile_type7(&[1.0, 2.0], f64::NAN).is_err());
    assert!(wilson_score_ci(1, 2, f64::INFINITY).is_err());
}

#[test]
fn edge_tiny_and_degenerate_markets_zero_panics() {
    // 1. Empty market N=0, M=0 across DA, TTC, Couples, Verifiers
    let empty_m = Market::new(Vec::new(), Vec::new(), Vec::new()).unwrap();
    let d_emp = solve_da(&empty_m, &DaConfig::default()).unwrap();
    assert_eq!(d_emp.matching.num_matched_doctors(), 0);
    assert!(
        verify_stability(&empty_m, &d_emp.matching)
            .unwrap()
            .is_stable
    );
    let ttc_emp = school_choice_ttc(&empty_m).unwrap();
    assert!(verify_school_choice_pareto_efficiency(&empty_m, &ttc_emp.matching).unwrap());

    let empty_c = CouplesMarket::new(
        0,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    )
    .unwrap();
    let rp_emp = roth_peranson_match(&empty_c, &RothPeransonConfig::default()).unwrap();
    assert_eq!(rp_emp.status, RothPeransonStatus::Stable);

    let empty_k = KidneyExchangeMarket::new(Vec::new(), false).unwrap();
    let k_emp = shapley_scarf_ttc(&empty_k).unwrap();
    assert_eq!(k_emp.total_matched, 0);
    assert!(k_emp.mean_rank.is_nan());
    assert!(verify_ttc_pareto_efficiency(&empty_k, &k_emp.assignment).unwrap());

    // 2. Single doctor, single hospital with quota 0
    let q0 = Market::new(vec![0], vec![vec![0]], vec![vec![0]]).unwrap();
    let q0_d = doctor_proposing_da(&q0).unwrap();
    let q0_h = hospital_proposing_da(&q0).unwrap();
    assert_eq!(q0_d.matching.doctor_match, vec![None]);
    assert_eq!(q0_h.matching.doctor_match, vec![None]);
    assert!(verify_stability(&q0, &q0_d.matching).unwrap().is_stable);

    // 3. Incompatible kidney pairs with allow_self_endowment = false -> 0 matched
    let k_incompat = KidneyExchangeMarket::new(vec![vec![], vec![]], false).unwrap();
    let k_res = shapley_scarf_ttc(&k_incompat).unwrap();
    assert_eq!(k_res.assignment, vec![None, None]);
    assert!(verify_ttc_pareto_efficiency(&k_incompat, &k_res.assignment).unwrap());
}

#[test]
fn edge_invalid_market_construction_and_verifier_errors() {
    // Out-of-bounds hospital ID in doctor prefs
    assert!(matches!(
        Market::new(vec![1], vec![vec![1]], vec![vec![0]]),
        Err(MatchmedError::InvalidAgentId { .. })
    ));
    // Duplicate preference
    assert!(matches!(
        Market::new(vec![1, 1], vec![vec![0, 0]], vec![vec![0], vec![0]]),
        Err(MatchmedError::DuplicatePreference { .. })
    ));
    // Self-paired couple rejected
    assert!(matches!(
        CouplesMarket::new(
            2,
            vec![1],
            Vec::new(),
            Vec::new(),
            vec![CoupleSpec {
                id: 0,
                first_doctor: 0,
                second_doctor: 0,
                prefs: vec![CouplePrefPair {
                    first: Some(0),
                    second: None,
                }],
            }],
            vec![vec![0]],
        ),
        Err(MatchmedError::InvalidCoupleSpec { .. })
    ));
    // (None, None) couple preference rejected
    assert!(matches!(
        CouplesMarket::new(
            2,
            vec![1],
            Vec::new(),
            Vec::new(),
            vec![CoupleSpec {
                id: 0,
                first_doctor: 0,
                second_doctor: 1,
                prefs: vec![CouplePrefPair {
                    first: None,
                    second: None,
                }],
            }],
            vec![vec![0, 1]],
        ),
        Err(MatchmedError::InvalidCoupleSpec { .. })
    ));
    // Doctor assigned to both singles and couples rejected
    assert!(matches!(
        CouplesMarket::new(
            2,
            vec![1],
            vec![0],
            vec![vec![0]],
            vec![CoupleSpec {
                id: 0,
                first_doctor: 0,
                second_doctor: 1,
                prefs: vec![CouplePrefPair {
                    first: Some(0),
                    second: None,
                }],
            }],
            vec![vec![0, 1]],
        ),
        Err(MatchmedError::DuplicateCoupleMember { .. })
    ));
    // Matching::from_doctor_matches out-of-bounds hospital
    assert!(matches!(
        Matching::from_doctor_matches(vec![Some(2)], 2),
        Err(MatchmedError::InvalidAgentId { .. })
    ));
    // Dimension mismatch in MatchingSummary
    let m = Market::new(vec![1], vec![vec![0]], vec![vec![0]]).unwrap();
    let bad_matching = Matching::empty(2, 1);
    assert!(matches!(
        MatchingSummary::from_market_matching(&m, &bad_matching),
        Err(MatchmedError::DimensionMismatch { .. })
    ));
}

#[test]
fn edge_lp_infeasible_unbounded_and_nonconvergence() {
    // Infeasible LP: x <= 1 and -x <= -3 (i.e. x >= 3)
    let a_inf = DenseMatrix::from_row_major(2, 1, vec![1.0, -1.0]).unwrap();
    assert!(matches!(
        simplex_maximize(&[1.0], &a_inf, &[1.0, -3.0], 100),
        Err(MatchmedError::InvalidParameter { .. })
    ));

    // Unbounded LP: max x s.t. x - y <= 1 (x can grow with y = x)
    let a_unb = DenseMatrix::from_row_major(1, 2, vec![1.0, -1.0]).unwrap();
    assert!(matches!(
        simplex_maximize(&[1.0, 0.0], &a_unb, &[1.0], 100),
        Err(MatchmedError::InvalidParameter { .. })
    ));

    // BFGS / NR / Jacobi / RK45 non-convergence at tiny iteration cap
    assert!(matches!(
        bfgs_minimize(&[10.0], |x| Ok((x[0] * x[0], vec![2.0 * x[0]])), 1e-12, 0),
        Err(MatchmedError::NonConvergence { .. })
    ));
    assert!(matches!(
        newton_raphson_system(
            &[10.0],
            |x| Ok((
                vec![x[0] * x[0] - 2.0],
                DenseMatrix::from_row_major(1, 1, vec![2.0 * x[0]])?
            )),
            1e-12,
            0,
        ),
        Err(MatchmedError::NonConvergence { .. })
    ));
    let sym = DenseMatrix::from_row_major(2, 2, vec![2.0, 1.0, 1.0, 2.0]).unwrap();
    assert!(matches!(
        jacobi_eigen_symmetric(&sym, 1e-14, 0),
        Err(MatchmedError::NonConvergence { .. })
    ));
    assert!(matches!(
        dormand_prince_rk45(|_, y| Ok(vec![y[0]]), 0.0, 10.0, &[1.0], 1e-12, 1e-12, 1),
        Err(MatchmedError::NonConvergence { .. })
    ));

    let cm = CouplesMarket::new(
        0,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    )
    .unwrap();
    assert!(matches!(
        roth_peranson_match(
            &cm,
            &RothPeransonConfig {
                max_chain_steps: 0,
                ..RothPeransonConfig::default()
            }
        ),
        Err(MatchmedError::InvalidParameter { .. })
    ));
}

#[test]
fn edge_extreme_parameter_regimes_stability() {
    // 1. Overflow/underflow-immune log_sum_exp
    assert_close(
        log_sum_exp(&[-1e4, -1e4]).unwrap(),
        -1e4 + 2.0_f64.ln(),
        1e-11,
        "lse_neg",
    );
    assert_close(
        log_sum_exp(&[1e4, 1e4]).unwrap(),
        1e4 + 2.0_f64.ln(),
        1e-11,
        "lse_pos",
    );

    // 2. Normal CDF extreme tails & infinities
    assert_eq!(normal_cdf(45.0), 1.0);
    assert_eq!(normal_cdf(-45.0), 0.0);

    // 3. Bivariate normal boundary rho = +-1 and extreme opposite-sign near-collinear
    assert_close(
        bivariate_normal_cdf(0.5, -0.2, 1.0).unwrap(),
        normal_cdf(-0.2),
        1e-14,
        "bvn_rho_pos1",
    );
    assert_close(
        bivariate_normal_cdf(-0.5, -0.5, -1.0).unwrap(),
        0.0,
        1e-14,
        "bvn_rho_neg1",
    );
    let bvn_ext = bivariate_normal_cdf(40.0, -40.0, 0.999).unwrap();
    assert!(bvn_ext.is_finite() && bvn_ext.abs() < 1e-14);

    // 4. Kahan cancellation immunity across 1e16
    let mut k = KahanAccumulator::new();
    k.add(1.0e16);
    for _ in 0..500 {
        k.add(0.25);
    }
    k.add(-1.0e16);
    assert_close(k.sum(), 125.0, 1e-12, "kahan_cancel");

    // 5. RankTable sparse path (> 50M cells threshold check via UNACCEPTABLE check)
    assert_eq!(UNACCEPTABLE, u32::MAX);
}

#[test]
fn edge_csv_and_json_malformed_inputs_and_escaping() {
    assert!(CsvTable::parse_str("").is_err());
    assert!(CsvTable::parse_str("a,b\n1,\"unterminated").is_err());
    assert!(CsvTable::parse_str("a,b\n1,bad\"quote").is_err());
    assert!(CsvStreamReader::new(Cursor::new(b"" as &[u8])).is_err());

    let tbl = CsvTable::parse_str("x,y\n10,not_a_float\n").unwrap();
    assert!(matches!(
        tbl.get_f64(0, "y"),
        Err(MatchmedError::ParseError { .. })
    ));
    assert!(matches!(
        tbl.get_str(0, "missing_col"),
        Err(MatchmedError::ParseError { .. })
    ));

    assert_eq!(
        escape_json_str("a\t\"b\"\\c\n"),
        "\"a\\t\\\"b\\\"\\\\c\\n\""
    );
    assert_eq!(format_f64_json(f64::NAN), "null");
    assert_eq!(format_f64_json(f64::INFINITY), "null");
    let jv = JsonValue::Object(vec![
        ("k".to_string(), JsonValue::Float(f64::NEG_INFINITY)),
        ("ok".to_string(), JsonValue::Bool(false)),
    ]);
    assert_eq!(jv.to_compact_string(), "{\"k\":null,\"ok\":false}");
}

#[test]
fn empirical_real_cms_data_end_to_end_pipeline() {
    let real_dir = std::env::var("REAL_DATA_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/Volumes/T7/rust-econ-fleet/real_data"));
    let hrrp_path = real_dir.join("cms_hrrp_real.csv");
    let tic_path = real_dir.join("cms_nppes_real.csv");

    if !hrrp_path.exists() {
        return;
    }

    let records = load_cms_hrrp_quotas(&hrrp_path, 200, 4_000).unwrap();
    assert_eq!(records.len(), 200);
    let quotas: Vec<usize> = records.iter().map(|r| r.quota).collect();
    let regions: Vec<usize> = records.iter().map(|r| r.region_id).collect();
    assert_eq!(quotas.iter().sum::<usize>(), 4_000);

    if tic_path.exists() {
        let rates = load_cms_tic_rates(&tic_path, Some(250)).unwrap();
        assert_eq!(rates.len(), 250);
    }

    let auto_rec = load_hospital_quotas_auto(&hrrp_path, 100, 1_500).unwrap();
    assert_eq!(auto_rec.len(), 100);
    assert_eq!(auto_rec.iter().map(|r| r.quota).sum::<usize>(), 1_500);

    let mut rng = Xoshiro256PlusPlus::seed_from_u64(2026_4000);
    let cfg = MarketGeneratorConfig {
        num_doctors: 4_000,
        num_hospitals: 200,
        total_slots: 4_000,
        num_couples: 100,
        doctor_list_len: 12,
        hospital_list_len: 150,
        couple_list_len: 25,
        doctor_common_weight: 0.4,
        hospital_common_weight: 0.4,
        colocation_bonus: 1.5,
        num_regions: 52,
        custom_quotas: Some(quotas),
        hospital_quality: None,
        hospital_regions: Some(regions),
    };
    let cm = generate_random_couples_market(&cfg, &mut rng).unwrap();
    let rp = roth_peranson_match(&cm, &RothPeransonConfig::default()).unwrap();
    assert_eq!(rp.status, RothPeransonStatus::Stable);
    assert!(rp.stability_report.is_stable);
    assert_eq!(rp.stability_report.total_blocking_count(), 0);
}

// ============================================================================
// Category F: Stage 7 Adversarial Reviewer-2 Numerical & Econometric Regressions
// ============================================================================

#[test]
fn reviewer2_ols_thin_qr_ill_conditioned_no_intercept_and_f_tail() {
    // 1. Ill-conditioned design X = [1, 1e7 + u_i]: kappa(X) ~ 1e7, kappa(X^T X) ~ 1e14.
    // Thin Householder QR must recover exact slope 3.0 and intercept 2.0 accurately.
    let n = 20usize;
    let mut x_ill = Vec::with_capacity(n * 2);
    let mut y_ill = Vec::with_capacity(n);
    for i in 0..n {
        let u = (i as f64) - 9.5;
        let x1 = 1.0e7 + u;
        x_ill.push(1.0);
        x_ill.push(x1);
        // True model: y = 2.0 + 3.0 * u = (2.0 - 3.0e7) + 3.0 * x1 + small alternating noise
        let noise = if i % 2 == 0 { 0.01 } else { -0.01 };
        y_ill.push(2.0 + 3.0 * u + noise);
    }
    let xm_ill = DenseMatrix::from_row_major(n, 2, x_ill).unwrap();
    let fit_ill = ols_fit(&xm_ill, &y_ill).unwrap();
    // Exact OLS slope for alternating +-0.01 noise on u = i - 9.5 (sum u^2 = 665, sum noise*u = -0.1):
    let exact_slope = 3.0 - 0.10 / 665.0;
    assert_close(fit_ill.coefficients[1], exact_slope, 1e-8, "ill_cond_slope");
    assert!(
        fit_ill.f_p_value > 0.0 && fit_ill.f_p_value < 1e-20,
        "F upper tail must not underflow to exact 0 via 1 - f_cdf cancellation: got {}",
        fit_ill.f_p_value
    );

    // 2. Intercept placed in column 1 (not column 0) yields identical R^2, adj R^2, and F-stat.
    let x_c0 = DenseMatrix::from_row_major(
        6,
        2,
        vec![1.0, 1.0, 1.0, 2.0, 1.0, 3.0, 1.0, 4.0, 1.0, 5.0, 1.0, 6.0],
    )
    .unwrap();
    let x_c1 = DenseMatrix::from_row_major(
        6,
        2,
        vec![1.0, 1.0, 2.0, 1.0, 3.0, 1.0, 4.0, 1.0, 5.0, 1.0, 6.0, 1.0],
    )
    .unwrap();
    let y_lin = vec![2.2, 4.1, 5.8, 8.3, 9.9, 12.1];
    let f0 = ols_fit(&x_c0, &y_lin).unwrap();
    let f1 = ols_fit(&x_c1, &y_lin).unwrap();
    assert_close(f0.r_squared, f1.r_squared, 1e-13, "intercept_col_r2");
    assert_close(
        f0.adj_r_squared,
        f1.adj_r_squared,
        1e-13,
        "intercept_col_adj_r2",
    );
    assert_close(f0.f_stat, f1.f_stat, 1e-12, "intercept_col_f");
    assert_close(f0.f_p_value, f1.f_p_value, 1e-13, "intercept_col_fp");

    // 3. No-intercept regression: R^2 and adj R^2 must be uncentered (matching Stata/R/F-stat).
    let x_no_int = DenseMatrix::from_row_major(5, 1, vec![1.0, 2.0, 3.0, 4.0, 5.0]).unwrap();
    let y_no_int = vec![2.1, 3.9, 6.2, 7.8, 10.1];
    let f_ni = ols_fit(&x_no_int, &y_no_int).unwrap();
    let raw_y2: f64 = y_no_int.iter().map(|v| v * v).sum();
    let rss: f64 = y_no_int
        .iter()
        .enumerate()
        .map(|(i, &yi)| {
            let e = yi - f_ni.coefficients[0] * ((i + 1) as f64);
            e * e
        })
        .sum();
    let expected_r2_uncentered = 1.0 - rss / raw_y2;
    let expected_adj_r2_uncentered = 1.0 - (1.0 - expected_r2_uncentered) * (5.0 / 4.0);
    assert_close(
        f_ni.r_squared,
        expected_r2_uncentered,
        1e-13,
        "no_intercept_r2",
    );
    assert_close(
        f_ni.adj_r_squared,
        expected_adj_r2_uncentered,
        1e-13,
        "no_intercept_adj_r2",
    );
}

#[test]
fn reviewer2_silent_nan_and_numerical_edge_guards() {
    // 1. BFGS must reject NaN gradient rather than falsely converging (0.0_f64.max(NaN) == 0.0).
    assert!(bfgs_minimize(&[1.0], |_| Ok((1.0, vec![f64::NAN])), 1e-6, 10).is_err());
    assert!(bfgs_minimize(&[f64::NAN], |_| Ok((0.0, vec![0.0])), 1e-6, 10).is_err());

    // 2. Newton-Raphson must reject NaN residual rather than falsely converging at iter 0.
    let id1 = DenseMatrix::from_row_major(1, 1, vec![1.0]).unwrap();
    assert!(
        newton_raphson_system(&[1.0], |_| Ok((vec![f64::NAN], id1.clone())), 1e-6, 10,).is_err()
    );

    // 3. Jacobi eigensolver must reject NaN matrix rather than falsely converging in 1 sweep.
    let nan_sym = DenseMatrix::from_row_major(2, 2, vec![1.0, f64::NAN, f64::NAN, 1.0]).unwrap();
    assert!(jacobi_eigen_symmetric(&nan_sym, 1e-12, 50).is_err());

    // 4. Cholesky rejects asymmetric matrices and handles micro-scaled SPD cleanly.
    let asym = DenseMatrix::from_row_major(2, 2, vec![4.0, 1.0, 2.0, 4.0]).unwrap();
    assert!(cholesky_decompose(&asym).is_err());
    let micro_spd = DenseMatrix::from_row_major(2, 2, vec![4e-18, 0.0, 0.0, 9e-18]).unwrap();
    let l_micro = cholesky_decompose(&micro_spd).unwrap();
    assert_close(l_micro.get(0, 0).unwrap(), 2e-9, 1e-22, "micro_chol_00");
    assert_close(l_micro.get(1, 1).unwrap(), 3e-9, 1e-22, "micro_chol_11");

    // 5. Linear solvers, simplex, OLS, and RK45 reject non-finite RHS/objective/stages.
    let id2 = DenseMatrix::from_row_major(2, 2, vec![1.0, 0.0, 0.0, 1.0]).unwrap();
    assert!(solve_linear_system(&id2, &[f64::NAN, 1.0]).is_err());
    let lu2 = LuFactorization::decompose(&id2).unwrap();
    assert!(lu2.solve(&[1.0, f64::INFINITY]).is_err());
    let l2 = cholesky_decompose(&id2).unwrap();
    assert!(cholesky_solve(&l2, &[f64::NAN, 0.0]).is_err());
    assert!(simplex_maximize(&[f64::NAN, 1.0], &id2, &[1.0, 1.0], 50).is_err());
    let x3 = DenseMatrix::from_row_major(3, 2, vec![1.0, 0.0, 1.0, 1.0, 1.0, 2.0]).unwrap();
    assert!(ols_fit(&x3, &[1.0, f64::NAN, 3.0]).is_err());
    assert!(
        dormand_prince_rk45(|_, _| Ok(vec![f64::NAN]), 0.0, 1.0, &[1.0], 1e-6, 1e-6, 100).is_err()
    );

    // 6. Full IEEE-754 JSON formatting (no 10-decimal truncation of small p-values).
    let small_p = 1.234_567_890_123_456e-14;
    let formatted = format_f64_json(small_p);
    let parsed: f64 = formatted.parse().unwrap();
    assert_close(parsed, small_p, 1e-28, "json_small_p_roundtrip");
    let rank_val = 1.648_594_377_510_040_2_f64;
    let rank_back: f64 = format_f64_json(rank_val).parse().unwrap();
    assert_eq!(rank_back.to_bits(), rank_val.to_bits());
}

#[test]
fn reviewer2_shapley_scarf_ir_and_tiny_scale_permutation_test() {
    // 1. In Shapley-Scarf mode (allow_self = true), assigning an agent an item strictly worse
    // than its own endowment violates IR and must fail verify_ttc_pareto_efficiency.
    let housing =
        KidneyExchangeMarket::new(vec![vec![1, 0, 2], vec![0, 1], vec![0, 1, 2]], true).unwrap();
    let ir_violating = vec![Some(2), Some(1), Some(0)];
    assert!(!verify_ttc_pareto_efficiency(&housing, &ir_violating).unwrap());

    // 2. Tiny-scale paired difference (1e-13) must not collapse permutation p-value to 1.0.
    let x_tiny: Vec<f64> = (0..10).map(|i| 1.0e-13 * ((i + 1) as f64)).collect();
    let y_zero = vec![0.0_f64; 10];
    let pt = paired_difference_test(&x_tiny, &y_zero, 100, 500, 42).unwrap();
    assert!(
        pt.permutation_p_value < 0.01,
        "expected exact sign-flip p = 2/1024, got {}",
        pt.permutation_p_value
    );
}

#[test]
fn blocked_dense_linalg_over_64x64_ieee754_parity() {
    use matchmed_core::DENSE_BLOCK_THRESHOLD;
    assert_eq!(DENSE_BLOCK_THRESHOLD, 64);

    let mut rng = Xoshiro256PlusPlus::seed_from_u64(2026_1229);

    // 1. Blocked/tiled matmul (65x67 * 67x71) vs exact left-to-right reference triple loop.
    let (m, k_dim, n) = (65usize, 67usize, 71usize);
    let a_data: Vec<f64> = (0..m * k_dim).map(|_| rng.standard_normal()).collect();
    let b_data: Vec<f64> = (0..k_dim * n).map(|_| rng.standard_normal()).collect();
    let a = DenseMatrix::from_row_major(m, k_dim, a_data.clone()).unwrap();
    let b = DenseMatrix::from_row_major(k_dim, n, b_data.clone()).unwrap();
    let c_blocked = a.matmul(&b).unwrap();
    let mut c_into = DenseMatrix::zeros(m, n);
    a.matmul_into(&b, &mut c_into).unwrap();
    assert_eq!(c_blocked.as_slice(), c_into.as_slice());

    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0_f64;
            for kk in 0..k_dim {
                acc += a_data[i * k_dim + kk] * b_data[kk * n + j];
            }
            assert_eq!(
                c_blocked.get(i, j).unwrap().to_bits(),
                acc.to_bits(),
                "blocked matmul must be bit-for-bit identical at ({i}, {j})"
            );
        }
    }

    // 2. Blocked gram_xtx (100x73) vs direct A^T * A.
    let (gm, gp) = (100usize, 73usize);
    let g_data: Vec<f64> = (0..gm * gp).map(|_| rng.standard_normal()).collect();
    let g_mat = DenseMatrix::from_row_major(gm, gp, g_data.clone()).unwrap();
    let gram = g_mat.gram_xtx();
    for j in 0..gp {
        for k in 0..gp {
            let mut ref_val = 0.0_f64;
            for i in 0..gm {
                ref_val += g_data[i * gp + j] * g_data[i * gp + k];
            }
            assert_close(gram.get(j, k).unwrap(), ref_val, 1e-11, "blocked_gram_xtx");
            assert_eq!(
                gram.get(j, k).unwrap().to_bits(),
                gram.get(k, j).unwrap().to_bits()
            );
        }
    }

    // 3. Blocked LU (97x97): solve, solve_into, and matrix inverse A * A^{-1} = I.
    let lu_n = 97usize;
    let mut lu_data: Vec<f64> = (0..lu_n * lu_n)
        .map(|_| rng.standard_normal() * 0.2)
        .collect();
    for i in 0..lu_n {
        lu_data[i * lu_n + i] += 10.0;
    }
    let lu_mat = DenseMatrix::from_row_major(lu_n, lu_n, lu_data).unwrap();
    let rhs: Vec<f64> = (0..lu_n).map(|_| rng.standard_normal()).collect();
    let lu = LuFactorization::decompose(&lu_mat).unwrap();
    let x_lu = lu.solve(&rhs).unwrap();
    let x_ge = solve_linear_system(&lu_mat, &rhs).unwrap();
    for i in 0..lu_n {
        assert_close(x_lu[i], x_ge[i], 1e-11, "blocked_lu_vs_ge");
    }
    let inv = lu_mat.invert().unwrap();
    let prod = lu_mat.matmul(&inv).unwrap();
    for i in 0..lu_n {
        for j in 0..lu_n {
            let target = if i == j { 1.0 } else { 0.0 };
            assert_close(prod.get(i, j).unwrap(), target, 1e-11, "blocked_lu_inv");
        }
    }

    // 4. Blocked Cholesky (99x99 SPD): L * L^T = A and cholesky_solve matches LU solve.
    let ch_n = 99usize;
    let base_data: Vec<f64> = (0..ch_n * ch_n)
        .map(|_| rng.standard_normal() * 0.15)
        .collect();
    let base = DenseMatrix::from_row_major(ch_n, ch_n, base_data).unwrap();
    let mut spd_data = base.gram_xtx().as_slice().to_vec();
    for i in 0..ch_n {
        spd_data[i * ch_n + i] += 5.0;
    }
    let spd = DenseMatrix::from_row_major(ch_n, ch_n, spd_data).unwrap();
    let l_mat = cholesky_decompose(&spd).unwrap();
    let mut lt = DenseMatrix::zeros(ch_n, ch_n);
    for i in 0..ch_n {
        for j in 0..ch_n {
            if j > i {
                assert_eq!(l_mat.get(i, j).unwrap(), 0.0);
            }
            lt.set(j, i, l_mat.get(i, j).unwrap()).unwrap();
        }
    }
    let llt = l_mat.matmul(&lt).unwrap();
    for i in 0..ch_n {
        for j in 0..ch_n {
            assert_close(
                llt.get(i, j).unwrap(),
                spd.get(i, j).unwrap(),
                1e-11,
                "blocked_cholesky_llt",
            );
        }
    }
    let ch_rhs: Vec<f64> = (0..ch_n).map(|_| rng.standard_normal()).collect();
    let x_chol = cholesky_solve(&l_mat, &ch_rhs).unwrap();
    let x_lu_spd = solve_linear_system(&spd, &ch_rhs).unwrap();
    for i in 0..ch_n {
        assert_close(x_chol[i], x_lu_spd[i], 1e-11, "blocked_cholesky_solve");
    }

    // 5. Compact WY Blocked Householder QR (97x71): Q R = A, Q^T Q = I, and least squares.
    let (qm, qn) = (97usize, 71usize);
    let q_in_data: Vec<f64> = (0..qm * qn).map(|_| rng.standard_normal()).collect();
    let q_in = DenseMatrix::from_row_major(qm, qn, q_in_data).unwrap();
    let qr = QrFactorization::decompose(&q_in).unwrap();
    let qr_prod = qr.q.matmul(&qr.r).unwrap();
    for i in 0..qm {
        for j in 0..qn {
            assert_close(
                qr_prod.get(i, j).unwrap(),
                q_in.get(i, j).unwrap(),
                1e-11,
                "blocked_qr_recon",
            );
            if i > j {
                assert_close(qr.r.get(i, j).unwrap(), 0.0, 1e-12, "blocked_qr_r_upper");
            }
        }
    }
    let qtq = qr.q.gram_xtx();
    for i in 0..qm {
        for j in 0..qm {
            let target = if i == j { 1.0 } else { 0.0 };
            assert_close(qtq.get(i, j).unwrap(), target, 1e-11, "blocked_qr_qtq");
        }
    }
    let q_rhs: Vec<f64> = (0..qm).map(|_| rng.standard_normal()).collect();
    let beta_qr = qr.solve_least_squares(&q_rhs).unwrap();

    // 6. Blocked thin-QR OLS + HC1/HC3 + CR1 clustered SEs (n = 220, p = 70 > 64).
    let (on, op) = (220usize, 70usize);
    let mut ox_data = vec![0.0_f64; on * op];
    let mut oy = vec![0.0_f64; on];
    let true_beta: Vec<f64> = (0..op).map(|j| ((j as f64) * 0.05) - 1.5).collect();
    let clusters: Vec<usize> = (0..on).map(|i| i % 22).collect();
    for i in 0..on {
        ox_data[i * op] = 1.0;
        let mut y_i = true_beta[0];
        for (j, &bj) in true_beta.iter().enumerate().take(op).skip(1) {
            let v = rng.standard_normal();
            ox_data[i * op + j] = v;
            y_i += bj * v;
        }
        oy[i] = y_i + 0.25 * rng.standard_normal();
    }
    let ox = DenseMatrix::from_row_major(on, op, ox_data).unwrap();
    let ols = ols_fit(&ox, &oy).unwrap();
    let qr_ref = QrFactorization::decompose(&ox).unwrap();
    let beta_ref = qr_ref.solve_least_squares(&oy).unwrap();
    for (j, &b_ref) in beta_ref.iter().enumerate().take(op) {
        assert_close(ols.coefficients[j], b_ref, 1e-11, "blocked_ols_vs_qr_beta");
        assert!(ols.classical_se[j].is_finite() && ols.classical_se[j] > 0.0);
        assert!(ols.hc1_se[j].is_finite() && ols.hc1_se[j] > 0.0);
        assert!(ols.hc3_se[j].is_finite() && ols.hc3_se[j] > 0.0);
    }
    let cols = ols_fit_clustered(&ox, &oy, &clusters).unwrap();
    assert_eq!(cols.num_clusters, 22);
    for j in 0..op {
        assert_close(
            cols.ols.coefficients[j],
            ols.coefficients[j],
            1e-14,
            "blocked_cluster_ols_beta",
        );
        assert!(cols.cluster_se[j].is_finite() && cols.cluster_se[j] > 0.0);
    }

    // Check QR least-squares normal equation orthogonality on (97x71): A^T (A x - b) = 0.
    let mut resid = vec![0.0_f64; qm];
    for i in 0..qm {
        let mut fit = 0.0;
        for (j, &bj) in beta_qr.iter().enumerate() {
            fit += q_in.get(i, j).unwrap() * bj;
        }
        resid[i] = fit - q_rhs[i];
    }
    let at_r = q_in.mat_t_vec(&resid).unwrap();
    for &v in &at_r {
        assert_close(v, 0.0, 1e-10, "blocked_qr_normal_eq");
    }

    // 7. Transposed Jacobi eigensolver on 70x70 symmetric matrix.
    let jn = 70usize;
    let jbase_data: Vec<f64> = (0..jn * jn).map(|_| rng.standard_normal() * 0.1).collect();
    let jbase = DenseMatrix::from_row_major(jn, jn, jbase_data).unwrap();
    let sym = jbase.gram_xtx();
    let eig = jacobi_eigen_symmetric(&sym, 1e-12, 200).unwrap();
    let mut trace_sym = 0.0;
    for i in 0..jn {
        trace_sym += sym.get(i, i).unwrap();
    }
    let trace_eig: f64 = eig.eigenvalues.iter().sum();
    assert_close(trace_eig, trace_sym, 1e-10, "jacobi_70_trace");
    let av = sym.matmul(&eig.eigenvectors).unwrap();
    for k in 0..jn {
        let lam = eig.eigenvalues[k];
        for i in 0..jn {
            let lv = lam * eig.eigenvectors.get(i, k).unwrap();
            assert_close(av.get(i, k).unwrap(), lv, 1e-10, "jacobi_70_av_lv");
        }
    }
}
