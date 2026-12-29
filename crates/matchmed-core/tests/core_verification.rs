use std::io::Cursor;
use std::path::PathBuf;

use matchmed_core::{
    beta_fn, bfgs_minimize, bivariate_normal_cdf, bootstrap_mean_ci, chi2_cdf, chi2_inv_cdf,
    cholesky_decompose, cholesky_solve, compute_stable_core_bounds, doctor_proposing_da,
    dormand_prince_rk45, f_cdf, f_inv_cdf, generate_random_couples_market, generate_random_market,
    hamilton_apportion, hospital_proposing_da, jacobi_eigen_symmetric, lanczos_symmetric_eigen,
    ln_beta, ln_gamma, load_cms_hrrp_quotas, load_cms_tic_rates, load_hospital_quotas_auto,
    log_sum_exp, newton_raphson_system, normal_cdf, normal_inv_cdf, ols_fit, ols_fit_clustered,
    paired_difference_test, quantile_type7, regularized_incomplete_beta,
    regularized_incomplete_gamma_p, regularized_incomplete_gamma_q, roth_peranson_match,
    run_monte_carlo, run_thickness_meta_regression, school_choice_ttc, shapley_scarf_ttc,
    simplex_maximize, solve_linear_system, solve_rothblum_lp, student_t_cdf, student_t_critical,
    student_t_inv_cdf, student_t_two_sided_pvalue, two_sample_permutation_test,
    verify_couples_stability, verify_school_choice_pareto_efficiency, verify_stability,
    verify_ttc_pareto_efficiency, wilson_score_ci, CoupleInsertionOrder, CouplePrefPair,
    CoupleSpec, CouplesMarket, CsrMatrix, CsvStreamReader, CsvTable, DenseMatrix, JsonValue,
    KahanAccumulator, KidneyExchangeMarket, LuFactorization, Market, MarketGeneratorConfig,
    Matching, MatchmedError, MonteCarloConfig, ProposingSide, QrFactorization, RothPeransonConfig,
    RothPeransonStatus, TruncationSide, WelfordStats, Xoshiro256PlusPlus, Xoshiro256StarStar,
    Z_975,
};

#[test]
fn linalg_precision_and_decompositions() {
    // 1. Kahan-Babuska-Neumaier compensated summation.
    let mut kahan = KahanAccumulator::new();
    kahan.add(1.0e16);
    for _ in 0..10_000 {
        kahan.add(1.0);
    }
    kahan.add(-1.0e16);
    assert!((kahan.sum() - 10_000.0).abs() < 1e-12);

    // 2. Welford + Chan-Golub-LeVeque parallel merge equivalence.
    let xs = [2.5, 4.1, 7.3, 1.9, 9.8, 3.3, 6.2, 5.5, 8.4, 2.0];
    let mut full = WelfordStats::new();
    for &x in &xs {
        full.push(x).unwrap();
    }
    let mut left = WelfordStats::new();
    let mut right = WelfordStats::new();
    for &x in &xs[..4] {
        left.push(x).unwrap();
    }
    for &x in &xs[4..] {
        right.push(x).unwrap();
    }
    let merged = left.merge(&right);
    assert_eq!(merged.count(), full.count());
    assert!((merged.mean().unwrap() - full.mean().unwrap()).abs() < 1e-14);
    assert!((merged.sample_variance().unwrap() - full.sample_variance().unwrap()).abs() < 1e-13);

    // 3. Partial-pivoting LU solve & determinant.
    let a =
        DenseMatrix::from_row_major(3, 3, vec![2.0, 1.0, -1.0, -3.0, -1.0, 2.0, -2.0, 1.0, 2.0])
            .unwrap();
    let b = vec![8.0, -11.0, -3.0];
    let lu = LuFactorization::decompose(&a).unwrap();
    let x_lu = lu.solve(&b).unwrap();
    let x_ge = solve_linear_system(&a, &b).unwrap();
    let expected = [2.0, 3.0, -1.0];
    for i in 0..3 {
        assert!((x_lu[i] - expected[i]).abs() < 1e-13);
        assert!((x_ge[i] - expected[i]).abs() < 1e-13);
    }
    assert!((lu.determinant() - (-1.0)).abs() < 1e-13);

    // 4. Cholesky SPD solve.
    let spd = DenseMatrix::from_row_major(
        3,
        3,
        vec![4.0, 12.0, -16.0, 12.0, 37.0, -43.0, -16.0, -43.0, 98.0],
    )
    .unwrap();
    let chol = cholesky_decompose(&spd).unwrap();
    let rhs = vec![4.0, 13.0, -10.0];
    let x_chol = cholesky_solve(&chol, &rhs).unwrap();
    let x_lu_spd = solve_linear_system(&spd, &rhs).unwrap();
    for i in 0..3 {
        assert!((x_chol[i] - x_lu_spd[i]).abs() < 1e-12);
    }

    // 5. Householder QR least squares vs OLS fit + HC3 inference.
    let x_mat = DenseMatrix::from_row_major(
        6,
        2,
        vec![1.0, 1.0, 1.0, 2.0, 1.0, 3.0, 1.0, 4.0, 1.0, 5.0, 1.0, 6.0],
    )
    .unwrap();
    let y = vec![2.1, 3.9, 6.2, 8.1, 9.8, 12.2];
    let qr = QrFactorization::decompose(&x_mat).unwrap();
    let beta_qr = qr.solve_least_squares(&y).unwrap();
    let ols = ols_fit(&x_mat, &y).unwrap();
    assert_eq!(ols.df_resid, 4);
    for (j, &b_qr) in beta_qr.iter().enumerate().take(2) {
        assert!((b_qr - ols.coefficients[j]).abs() < 1e-12);
        assert!(ols.classical_se[j] > 0.0);
        assert!(ols.hc3_se[j] > 0.0);
    }
    let pvals = ols.hc3_p_values().unwrap();
    assert!(pvals[1] < 1e-4);
    assert!(ols.r_squared > 0.99);

    // 6. Symmetric Jacobi eigensolver.
    let sym = DenseMatrix::from_row_major(3, 3, vec![6.0, 2.0, 1.0, 2.0, 3.0, 1.0, 1.0, 1.0, 1.0])
        .unwrap();
    let eig = jacobi_eigen_symmetric(&sym, 1e-14, 100).unwrap();
    // Trace equals sum of eigenvalues: 6 + 3 + 1 = 10.
    let trace_evals: f64 = eig.eigenvalues.iter().sum();
    assert!((trace_evals - 10.0).abs() < 1e-12);
    // Check A v_k = lambda_k v_k.
    for k in 0..3 {
        let lam = eig.eigenvalues[k];
        for i in 0..3 {
            let mut av_i = 0.0;
            for j in 0..3 {
                av_i += sym.get(i, j).unwrap() * eig.eigenvectors.get(j, k).unwrap();
            }
            let lv_i = lam * eig.eigenvectors.get(i, k).unwrap();
            assert!((av_i - lv_i).abs() < 1e-12);
        }
    }

    // 7. Sparse CSR matvec & mat_t_vec.
    let csr = CsrMatrix::from_triplets(
        3,
        3,
        &[
            (0, 0, 2.0),
            (0, 2, -1.0),
            (1, 1, 3.5),
            (2, 0, 4.0),
            (2, 0, 1.0),
        ],
    )
    .unwrap();
    assert_eq!(csr.nnz(), 4);
    let mv = csr.matvec(&[1.0, 2.0, 3.0]).unwrap();
    assert!((mv[0] - (-1.0)).abs() < 1e-14);
    assert!((mv[1] - 7.0).abs() < 1e-14);
    assert!((mv[2] - 5.0).abs() < 1e-14);
    let mtv = csr.mat_t_vec(&[1.0, 1.0, 1.0]).unwrap();
    assert!((mtv[0] - 7.0).abs() < 1e-14);
    assert!((mtv[1] - 3.5).abs() < 1e-14);
    assert!((mtv[2] - (-1.0)).abs() < 1e-14);

    // 8. Two-phase simplex LP with negative RHS (Phase I active).
    // Maximize 3x + 2y s.t. x + y <= 4, -x - 2y <= -2 (i.e. x + 2y >= 2), x <= 3.
    let lp_a = DenseMatrix::from_row_major(3, 2, vec![1.0, 1.0, -1.0, -2.0, 1.0, 0.0]).unwrap();
    let lp_b = vec![4.0, -2.0, 3.0];
    let lp_c = vec![3.0, 2.0];
    let lp_sol = simplex_maximize(&lp_c, &lp_a, &lp_b, 1_000).unwrap();
    assert!((lp_sol.x[0] - 3.0).abs() < 1e-10);
    assert!((lp_sol.x[1] - 1.0).abs() < 1e-10);
    assert!((lp_sol.objective - 11.0).abs() < 1e-10);
}

#[test]
fn special_functions_and_distributions_precision() {
    // Log-gamma exact values: Gamma(1)=1, Gamma(5)=24, Gamma(0.5)=sqrt(pi).
    assert!(ln_gamma(1.0).abs() < 1e-14);
    assert!((ln_gamma(5.0) - 24.0_f64.ln()).abs() < 1e-13);
    assert!((ln_gamma(0.5) - std::f64::consts::PI.sqrt().ln()).abs() < 1e-13);

    // Normal CDF and inverse CDF roundtrip to 1e-13 across extreme tails.
    assert!((normal_cdf(0.0) - 0.5).abs() < 1e-15);
    assert!((normal_cdf(Z_975) - 0.975).abs() < 1e-13);
    for &p in &[
        1e-6,
        1e-4,
        0.01,
        0.025,
        0.1,
        0.5,
        0.9,
        0.975,
        0.9999,
        1.0 - 1e-6,
    ] {
        let z = normal_inv_cdf(p).unwrap();
        let p_back = normal_cdf(z);
        assert!(
            (p_back - p).abs() < 1e-13,
            "normal roundtrip failed at p={p}: z={z}, p_back={p_back}"
        );
    }

    // Student-t exact critical values vs exact analytical closed-form values (df=1 Cauchy, df=10 polynomial).
    let t_df1 = student_t_critical(1, 0.05).unwrap();
    let exact_cauchy_975 = 1.0 / (std::f64::consts::PI * 0.025).tan();
    assert!(
        (t_df1 - exact_cauchy_975).abs() < 1e-12,
        "t_df1={t_df1}, exact={exact_cauchy_975}"
    );
    let exact_t_df10 = 2.228_138_851_986_273;
    let t_df10 = student_t_critical(10, 0.05).unwrap();
    assert!((t_df10 - exact_t_df10).abs() < 1e-12);
    let p_df10 = student_t_two_sided_pvalue(exact_t_df10, 10).unwrap();
    assert!((p_df10 - 0.05).abs() < 1e-12);

    // Incomplete gamma, chi-square, beta, and F CDFs.
    let p_g = regularized_incomplete_gamma_p(2.5, 3.0).unwrap();
    let q_g = regularized_incomplete_gamma_q(2.5, 3.0).unwrap();
    assert!((p_g + q_g - 1.0).abs() < 1e-14);
    // chi2(df=2) is Exponential(0.5): CDF(x) = 1 - exp(-x/2).
    let c2 = chi2_cdf(4.0, 2.0).unwrap();
    assert!((c2 - (1.0 - (-2.0_f64).exp())).abs() < 1e-13);
    // Incomplete beta symmetry: I_x(a, b) + I_{1-x}(b, a) = 1.
    assert!(
        (regularized_incomplete_beta(2.0, 5.0, 0.3) + regularized_incomplete_beta(5.0, 2.0, 0.7)
            - 1.0)
            .abs()
            < 1e-14
    );
    // F(1, 10) at t^2 where t = t_{10, 0.975} has CDF = 0.95.
    let f_val = f_cdf(t_df10 * t_df10, 1.0, 10.0).unwrap();
    assert!((f_val - 0.95).abs() < 1e-12);

    // Log-sum-exp overflow immunity & Wilson CI & quantile & Hamilton apportionment.
    let lse = log_sum_exp(&[1000.0, 1000.0]).unwrap();
    assert!((lse - (1000.0 + 2.0_f64.ln())).abs() < 1e-12);

    let (w_lo, w_hi) = wilson_score_ci(100, 100, Z_975).unwrap();
    assert!(w_lo > 0.95 && w_lo < 1.0 && (w_hi - 1.0).abs() < 1e-14);

    assert!((quantile_type7(&[10.0, 20.0, 30.0, 40.0], 0.25).unwrap() - 17.5).abs() < 1e-14);

    let quotas = hamilton_apportion(&[10.0, 20.0, 70.0], 103, 1).unwrap();
    assert_eq!(quotas.iter().sum::<usize>(), 103);
    assert!(quotas.iter().all(|&q| q >= 1));
}

#[test]
fn rng_samplers_and_io_streaming() {
    // Verify Xoshiro256StarStar & Xoshiro256PlusPlus moments & determinism.
    let mut r1 = Xoshiro256StarStar::seed_from_u64(42);
    let mut r2 = Xoshiro256StarStar::seed_from_u64(42);
    for _ in 0..100 {
        assert_eq!(r1.next_u64(), r2.next_u64());
    }
    let mut g_stats = WelfordStats::new();
    let mut b_stats = WelfordStats::new();
    for _ in 0..5_000 {
        // Gamma(shape=0.5, scale=2.0) has mean 1.0.
        g_stats.push(r1.gamma(0.5, 2.0).unwrap()).unwrap();
        // Beta(2, 6) has mean 0.25.
        b_stats.push(r1.beta(2.0, 6.0).unwrap()).unwrap();
    }
    assert!((g_stats.mean().unwrap() - 1.0).abs() < 0.08);
    assert!((b_stats.mean().unwrap() - 0.25).abs() < 0.02);

    let dir = r1.dirichlet(&[1.0, 2.0, 3.0]).unwrap();
    assert_eq!(dir.len(), 3);
    assert!((dir.iter().sum::<f64>() - 1.0).abs() < 1e-14);
    assert!(r1.student_t(5.0).unwrap().is_finite());

    let mut pp = Xoshiro256PlusPlus::seed_from_u64(99);
    assert!(pp.exponential(2.0).unwrap() > 0.0);
    assert!(pp.gamma(3.5, 1.5).unwrap() > 0.0);

    // Streaming CSV reader vs in-memory CsvTable parity with quoted commas & escaped quotes.
    let csv_data = "id,name,val\n1,\"General, \"\"Main\"\" Hospital\",12.5\n2,Rural Clinic,7.25\n";
    let table = CsvTable::parse_str(csv_data).unwrap();
    assert_eq!(table.rows.len(), 2);
    assert_eq!(table.get_i64(0, "id").unwrap(), 1);
    assert_eq!(
        table.get_str(0, "name").unwrap(),
        "General, \"Main\" Hospital"
    );
    assert!((table.get_f64(1, "val").unwrap() - 7.25).abs() < 1e-14);

    let mut stream = CsvStreamReader::new(Cursor::new(csv_data.as_bytes())).unwrap();
    assert_eq!(stream.headers(), &["id", "name", "val"]);
    let mut streamed = Vec::new();
    while let Some(rec) = stream.next_record().unwrap() {
        streamed.push(rec);
    }
    assert_eq!(streamed, table.rows);

    // Zero-dep JSON serialization.
    let jv = JsonValue::Object(vec![
        (
            "label".to_string(),
            JsonValue::String("a\"b\nc".to_string()),
        ),
        ("nan_val".to_string(), JsonValue::Float(f64::NAN)),
        (
            "arr".to_string(),
            JsonValue::Array(vec![JsonValue::Int(1), JsonValue::Bool(true)]),
        ),
    ]);
    let compact = jv.to_compact_string();
    assert_eq!(
        compact,
        "{\"label\":\"a\\\"b\\nc\",\"nan_val\":null,\"arr\":[1,true]}"
    );
}

#[test]
fn da_lattice_rural_hospitals_and_rothblum_lp_parity() {
    // Classic 3x3 instance with distinct doctor-optimal and hospital-optimal matchings.
    let m = Market::new(
        vec![1, 1, 1],
        vec![vec![0, 1, 2], vec![1, 2, 0], vec![2, 0, 1]],
        vec![vec![1, 2, 0], vec![2, 0, 1], vec![0, 1, 2]],
    )
    .unwrap();

    let core = compute_stable_core_bounds(&m).unwrap();
    assert_eq!(
        core.doctor_optimal.matching.doctor_match,
        vec![Some(0), Some(1), Some(2)]
    );
    assert_eq!(
        core.hospital_optimal.matching.doctor_match,
        vec![Some(2), Some(0), Some(1)]
    );
    assert_eq!(core.doctors_with_multiple_stable_partners, 3);
    assert!((core.core_fraction_doctors - 1.0).abs() < 1e-14);
    assert!(core.rural_hospitals_invariant_holds);

    let stab_d = verify_stability(&m, &core.doctor_optimal.matching).unwrap();
    let stab_h = verify_stability(&m, &core.hospital_optimal.matching).unwrap();
    assert!(stab_d.is_stable && stab_d.total_blocking_count() == 0);
    assert!(stab_h.is_stable && stab_h.total_blocking_count() == 0);

    // Exact bit-for-bit parity with Rothblum (1992) stability polytope LP across 15 random many-to-one markets!
    for seed in 1..=15 {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(1000 + seed);
        let cfg = MarketGeneratorConfig {
            num_doctors: 8,
            num_hospitals: 4,
            total_slots: 7,
            doctor_list_len: 4,
            hospital_list_len: 8,
            doctor_common_weight: 0.2,
            hospital_common_weight: 0.2,
            ..MarketGeneratorConfig::default()
        };
        let market = generate_random_market(&cfg, &mut rng).unwrap();
        let dpda = doctor_proposing_da(&market).unwrap();
        let hpda = hospital_proposing_da(&market).unwrap();
        let lp_d = solve_rothblum_lp(&market, ProposingSide::Doctor).unwrap();
        let lp_h = solve_rothblum_lp(&market, ProposingSide::Hospital).unwrap();

        assert!(
            dpda.matching.equals_assignment(&lp_d),
            "DPDA vs Rothblum LP mismatch on seed {seed}"
        );
        assert!(
            hpda.matching.equals_assignment(&lp_h),
            "HPDA vs Rothblum LP mismatch on seed {seed}"
        );
        assert!(verify_stability(&market, &dpda.matching).unwrap().is_stable);
        assert!(verify_stability(&market, &hpda.matching).unwrap().is_stable);
    }

    // Edge cases: empty market, q_h = 0, asymmetric acceptability, blocking-pair detection.
    let empty = Market::new(Vec::new(), Vec::new(), Vec::new()).unwrap();
    let empty_res = doctor_proposing_da(&empty).unwrap();
    assert!(
        verify_stability(&empty, &empty_res.matching)
            .unwrap()
            .is_stable
    );

    let zero_q = Market::new(
        vec![0, 2],
        vec![vec![0, 1], vec![0, 1]],
        vec![vec![0, 1], vec![1, 0]],
    )
    .unwrap();
    let zq_res = doctor_proposing_da(&zero_q).unwrap();
    assert_eq!(zq_res.matching.doctor_match, vec![Some(1), Some(1)]);
    assert!(
        verify_stability(&zero_q, &zq_res.matching)
            .unwrap()
            .is_stable
    );

    // Median stable matching on the 3x3 Knuth lattice is also stable.
    let med_matching = Matching::from_doctor_matches(vec![Some(1), Some(2), Some(0)], 3).unwrap();
    assert!(verify_stability(&m, &med_matching).unwrap().is_stable);

    // Inject an unstable matching and verify exact blocking-pair detection: (d0, h1) blocks [2, 1, 0].
    let bad_matching = Matching::from_doctor_matches(vec![Some(2), Some(1), Some(0)], 3).unwrap();
    let bad_report = verify_stability(&m, &bad_matching).unwrap();
    assert!(!bad_report.is_stable);
    assert!(bad_report
        .single_blocking_pairs
        .iter()
        .any(|bp| bp.doctor == 0 && bp.hospital == 1));

    // Duplicate preference rejection.
    let dup_err = Market::new(vec![1, 1], vec![vec![0, 0]], vec![vec![0], vec![0]]);
    assert!(matches!(
        dup_err,
        Err(MatchmedError::DuplicatePreference { .. })
    ));
}

#[test]
fn roth_peranson_couples_and_roth_1984_counterexample() {
    // 1. Canonical Roth (1984) counterexample: NO stable matching exists -> must detect cycle cleanly!
    // Couple c=(0,1) ranks ((0,1)), single s=2 ranks (0,1), h0 ranks (0,2), h1 ranks (2,1).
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

    let rp_cfg = RothPeransonConfig {
        max_chain_steps: 5_000,
        max_restarts: 2,
        insertion_order: CoupleInsertionOrder::InputOrder,
        detect_cycles: true,
    };
    let res84 = roth_peranson_match(&roth84, &rp_cfg).unwrap();
    assert!(res84.trace.cycle_detected);
    assert_eq!(res84.status, RothPeransonStatus::CycleLimitReached);
    assert!(!res84.stability_report.is_stable);
    assert!(
        res84.trace.chain_steps < 500,
        "cycle should be detected immediately, not hit step cap"
    );

    // 2. Same-hospital placement (h, h) with quota = 2 and single-partner fallback.
    let same_h = CouplesMarket::new(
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
                    first: Some(0),
                    second: None,
                },
            ],
        }],
        vec![vec![2, 3, 0, 1], vec![1, 0, 2, 3]],
    )
    .unwrap();
    let res_same = roth_peranson_match(&same_h, &RothPeransonConfig::default()).unwrap();
    assert_eq!(res_same.status, RothPeransonStatus::Stable);
    assert!(res_same.stability_report.is_stable);
    assert_eq!(res_same.matching.doctor_match[2], Some(0));
    assert_eq!(res_same.matching.doctor_match[3], Some(0));
    assert_eq!(res_same.matching.doctor_match[1], Some(1));
    assert_eq!(res_same.matching.doctor_match[0], None);

    // Verify worst-3 couple blocking detector catches a same-hospital block!
    let suboptimal = Matching::from_doctor_matches(vec![Some(0), Some(0), None, None], 2).unwrap();
    let sub_rep = verify_couples_stability(&same_h, &suboptimal).unwrap();
    assert!(!sub_rep.is_stable);
    assert_eq!(sub_rep.couple_blocking_coalitions.len(), 2);

    // 3. Medium residency market (500 doctors, 25 couples, 30 hospitals) must stabilize cleanly.
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(2026_0500);
    let med_cfg = MarketGeneratorConfig {
        num_doctors: 500,
        num_hospitals: 30,
        total_slots: 500,
        num_couples: 25,
        doctor_list_len: 12,
        hospital_list_len: 80,
        couple_list_len: 25,
        doctor_common_weight: 0.4,
        hospital_common_weight: 0.4,
        colocation_bonus: 1.5,
        num_regions: 6,
        ..MarketGeneratorConfig::default()
    };
    let couples_mkt = generate_random_couples_market(&med_cfg, &mut rng).unwrap();
    let rp_res = roth_peranson_match(&couples_mkt, &RothPeransonConfig::default()).unwrap();
    assert_eq!(rp_res.status, RothPeransonStatus::Stable);
    assert!(rp_res.stability_report.is_stable);
    assert_eq!(rp_res.stability_report.total_blocking_count(), 0);
}

#[test]
fn ttc_housing_kidney_and_school_choice_pareto_efficiency() {
    // 1. Classic Shapley-Scarf housing market: 0 prefers 1, 1 prefers 2, 2 prefers 0; 3 prefers 0, 3.
    let housing =
        KidneyExchangeMarket::new(vec![vec![1, 0], vec![2, 1], vec![0, 2], vec![0, 3]], true)
            .unwrap();
    let res = shapley_scarf_ttc(&housing).unwrap();
    assert_eq!(res.assignment, vec![Some(1), Some(2), Some(0), Some(3)]);
    assert_eq!(res.rounds, 2);
    assert_eq!(res.total_matched, 4);
    assert!(verify_ttc_pareto_efficiency(&housing, &res.assignment).unwrap());

    // 2. Subtle Pareto-domination detection (agent 0 indifferent, agents 1 & 2 strictly improve!).
    // Allocation: 0->1, 1->0, 2->None. Agent 1 prefers 2 over 0, agent 2 prefers 0 over None.
    // Reallocation 0->1, 1->2, 2->0 leaves 0 indifferent and strictly improves 1 and 2!
    let kidney_subtle =
        KidneyExchangeMarket::new(vec![vec![1], vec![2, 0], vec![0]], false).unwrap();
    let dominated = vec![Some(1), Some(0), None];
    assert!(
        !verify_ttc_pareto_efficiency(&kidney_subtle, &dominated).unwrap(),
        "verifier must detect Pareto improvement keeping agent 0 indifferent"
    );
    let k_ttc = shapley_scarf_ttc(&kidney_subtle).unwrap();
    assert_eq!(k_ttc.assignment, vec![Some(1), Some(2), Some(0)]);
    assert!(verify_ttc_pareto_efficiency(&kidney_subtle, &k_ttc.assignment).unwrap());

    // 3. Adversarial linear-time chain test (N = 2,000 agents where i prefers i-1, 0 prefers 0).
    let n_chain = 2_000;
    let chain_prefs: Vec<Vec<usize>> = (0..n_chain)
        .map(|i| if i == 0 { vec![0] } else { vec![i - 1, i] })
        .collect();
    let chain_mkt = KidneyExchangeMarket::new(chain_prefs, true).unwrap();
    let chain_res = shapley_scarf_ttc(&chain_mkt).unwrap();
    assert_eq!(chain_res.total_matched, n_chain);
    assert_eq!(chain_res.rounds, n_chain);
    assert!(verify_ttc_pareto_efficiency(&chain_mkt, &chain_res.assignment).unwrap());

    // 4. Abdulkadiroglu & Sonmez (2003) school choice TTC vs DPDA efficiency-stability trade-off.
    // 3 students, 3 schools (q=1):
    // s0: h1 > h0 > h2; s1: h0 > h1 > h2; s2: h0 > h1 > h2
    // h0 priority: s0 > s2 > s1; h1 priority: s1 > s0 > s2; h2 priority: s2 > s0 > s1.
    // TTC: s0->h1->s1->h0->s0 trades s0 & s1 immediately (s0->h1, s1->h0, s2->h2),
    // creating justified envy by s2 at h0 (s2 >_{h0} s1 and s2 prefers h0 to h2)!
    let sc_mkt = Market::new(
        vec![1, 1, 1],
        vec![vec![1, 0, 2], vec![0, 1, 2], vec![0, 1, 2]],
        vec![vec![0, 2, 1], vec![1, 0, 2], vec![2, 0, 1]],
    )
    .unwrap();
    let ttc_sc = school_choice_ttc(&sc_mkt).unwrap();
    assert_eq!(
        ttc_sc.matching.doctor_match,
        vec![Some(1), Some(0), Some(2)]
    );
    let ttc_stab = verify_stability(&sc_mkt, &ttc_sc.matching).unwrap();
    assert_eq!(ttc_stab.single_blocking_pairs.len(), 1);
    assert_eq!(ttc_stab.single_blocking_pairs[0].doctor, 2);
    assert_eq!(ttc_stab.single_blocking_pairs[0].hospital, 0);

    let dpda_sc = doctor_proposing_da(&sc_mkt).unwrap();
    assert!(
        verify_stability(&sc_mkt, &dpda_sc.matching)
            .unwrap()
            .is_stable
    );
    // TTC achieves strictly better doctor mean rank than DPDA on this instance.
    assert!(ttc_sc.summary.doctor_mean_rank < dpda_sc.summary.doctor_mean_rank);
}

#[test]
fn monte_carlo_thread_invariance_and_core_collapse() {
    // 1. Exact bit-for-bit thread-count invariance (1 thread vs 4 threads).
    let base_cfg = MonteCarloConfig {
        market_config: MarketGeneratorConfig {
            num_doctors: 40,
            num_hospitals: 10,
            total_slots: 40,
            doctor_list_len: 10,
            hospital_list_len: 40,
            doctor_common_weight: 0.3,
            hospital_common_weight: 0.3,
            ..MarketGeneratorConfig::default()
        },
        num_markets: 32,
        base_seed: 2026_1228,
        num_threads: 1,
        evaluate_truncation: true,
        truncation_side: TruncationSide::DoctorUnderHpda,
        truncation_retain_fraction: 0.7,
        truncation_sample_agents: 3,
        run_ttc_comparison: true,
    };

    let rep_1t = run_monte_carlo(&base_cfg).unwrap();
    let mut cfg_4t = base_cfg.clone();
    cfg_4t.num_threads = 4;
    let rep_4t = run_monte_carlo(&cfg_4t).unwrap();

    assert_eq!(rep_1t.threads_used, 1);
    assert_eq!(rep_4t.threads_used, 4);
    assert_eq!(rep_1t.stability_pass_rate.rate, 1.0);
    assert_eq!(rep_4t.stability_pass_rate.rate, 1.0);

    // Bit-for-bit equality across every statistical estimate.
    assert_eq!(
        rep_1t.dpda_doctor_rank.mean.to_bits(),
        rep_4t.dpda_doctor_rank.mean.to_bits()
    );
    assert_eq!(
        rep_1t.hpda_doctor_rank.mean.to_bits(),
        rep_4t.hpda_doctor_rank.mean.to_bits()
    );
    assert_eq!(
        rep_1t.core_fraction.mean.to_bits(),
        rep_4t.core_fraction.mean.to_bits()
    );
    assert_eq!(
        rep_1t.truncation_gain_rate.unwrap().rate.to_bits(),
        rep_4t.truncation_gain_rate.unwrap().rate.to_bits()
    );
    assert_eq!(
        rep_1t.ttc_doctor_rank.unwrap().mean.to_bits(),
        rep_4t.ttc_doctor_rank.unwrap().mean.to_bits()
    );
    assert!(rep_1t.to_json().contains("\"stability_pass_rate\""));

    // 2. Ashlagi-Kanoria-Leshno (2017) core-collapse test (balanced vs unbalanced uniform markets).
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
        num_markets: 40,
        base_seed: 777,
        num_threads: 4,
        evaluate_truncation: false,
        run_ttc_comparison: false,
        ..MonteCarloConfig::default()
    };
    let mut unbal_cfg = bal_cfg.clone();
    unbal_cfg.market_config.num_doctors = 33; // 3 extra doctors on long side

    let bal = run_monte_carlo(&bal_cfg).unwrap();
    let unbal = run_monte_carlo(&unbal_cfg).unwrap();
    assert!(
        unbal.core_fraction.mean < bal.core_fraction.mean,
        "unbalanced market core ({}) should collapse below balanced core ({})",
        unbal.core_fraction.mean,
        bal.core_fraction.mean
    );
    assert!(
        unbal.dpda_doctor_rank.mean > bal.dpda_doctor_rank.mean,
        "long-side doctors should get worse mean rank under excess demand"
    );
}

#[test]
fn real_cms_data_empirical_quota_and_match_validation() {
    let real_dir = std::env::var("REAL_DATA_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/Volumes/T7/rust-econ-fleet/real_data"));
    let hrrp_path = real_dir.join("cms_hrrp_real.csv");
    let tic_path = real_dir.join("cms_nppes_real.csv");

    if !hrrp_path.exists() {
        return;
    }

    // Load 1,000 real CMS facilities apportioned to exact 20,000 residency slots.
    let hospitals = load_cms_hrrp_quotas(&hrrp_path, 1_000, 20_000).unwrap();
    assert_eq!(hospitals.len(), 1_000);
    let quotas: Vec<usize> = hospitals.iter().map(|h| h.quota).collect();
    assert_eq!(quotas.iter().sum::<usize>(), 20_000);
    assert!(quotas.iter().all(|&q| q >= 1));

    // Verify empirical CMS TiC negotiated rates load cleanly.
    if tic_path.exists() {
        let rates = load_cms_tic_rates(&tic_path, Some(500)).unwrap();
        assert_eq!(rates.len(), 500);
        assert!(rates
            .iter()
            .all(|r| r.negotiated_rate >= 0.0 && r.negotiated_rate.is_finite()));
    }

    // Run a realistic 2,000-doctor, 100-hospital, 50-couple residency match parameterized from real CMS quotas!
    let h100 = load_cms_hrrp_quotas(&hrrp_path, 100, 2_000).unwrap();
    let q100: Vec<usize> = h100.iter().map(|h| h.quota).collect();
    let r100: Vec<usize> = h100.iter().map(|h| h.region_id).collect();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(2026_1228);
    let cfg = MarketGeneratorConfig {
        num_doctors: 2_000,
        num_hospitals: 100,
        total_slots: 2_000,
        num_couples: 50,
        doctor_list_len: 12,
        hospital_list_len: 150,
        couple_list_len: 25,
        doctor_common_weight: 0.4,
        hospital_common_weight: 0.4,
        colocation_bonus: 1.5,
        num_regions: 52,
        custom_quotas: Some(q100),
        hospital_quality: None,
        hospital_regions: Some(r100),
    };
    let cm = generate_random_couples_market(&cfg, &mut rng).unwrap();
    let rp = roth_peranson_match(&cm, &RothPeransonConfig::default()).unwrap();
    assert_eq!(rp.status, RothPeransonStatus::Stable);
    assert!(rp.stability_report.is_stable);
    assert_eq!(rp.stability_report.total_blocking_count(), 0);

    // Also verify auto-detect loader handles CMS HRRP seamlessly.
    let auto_h = load_hospital_quotas_auto(&hrrp_path, 50, 500).unwrap();
    assert_eq!(auto_h.len(), 50);
    assert_eq!(auto_h.iter().map(|r| r.quota).sum::<usize>(), 500);
}

#[test]
fn advanced_numerical_solvers_and_distributions_precision() {
    // 1. Beta and log-beta exact identities: B(2, 3) = 1! * 2! / 4! = 1/12.
    assert!((beta_fn(2.0, 3.0).unwrap() - 1.0 / 12.0).abs() < 1e-14);
    assert!((ln_beta(2.0, 3.0).unwrap() - (1.0_f64 / 12.0).ln()).abs() < 1e-14);

    // 2. Student-t CDF / inverse CDF roundtrip across integer and fractional df.
    for &df in &[1.0, 2.0, 3.5, 10.0, 100.0] {
        for &p in &[1e-4, 0.01, 0.025, 0.25, 0.5, 0.75, 0.975, 0.99, 1.0 - 1e-4] {
            let t = student_t_inv_cdf(p, df).unwrap();
            let p_back = student_t_cdf(t, df).unwrap();
            assert!(
                (p_back - p).abs() < 1e-12,
                "student_t roundtrip failed at df={df}, p={p}: t={t}, p_back={p_back}"
            );
        }
    }

    // 3. Chi-square and F inverse CDF roundtrips to < 1e-12.
    for &df in &[1.0, 2.0, 5.0, 25.0] {
        for &p in &[1e-4, 0.05, 0.5, 0.95, 0.999] {
            let x = chi2_inv_cdf(p, df).unwrap();
            let p_back = chi2_cdf(x, df).unwrap();
            assert!(
                (p_back - p).abs() < 1e-12,
                "chi2 roundtrip failed at df={df}, p={p}: x={x}, p_back={p_back}"
            );
        }
    }
    for &(d1, d2) in &[(1.0, 10.0), (3.0, 15.0), (10.0, 40.0)] {
        for &p in &[0.01, 0.25, 0.5, 0.95, 0.99] {
            let x = f_inv_cdf(p, d1, d2).unwrap();
            let p_back = f_cdf(x, d1, d2).unwrap();
            assert!(
                (p_back - p).abs() < 1e-12,
                "F roundtrip failed at ({d1},{d2}), p={p}: x={x}, p_back={p_back}"
            );
        }
    }

    // 4. Bivariate normal CDF: Sheppard's exact identity Phi_2(0, 0; rho) = 1/4 + arcsin(rho)/(2 pi),
    // symmetry, reflection identity, and overflow-free extreme opposite-sign regime.
    for &rho in &[-0.99_f64, -0.95, -0.5, 0.0, 0.5, 0.95, 0.99] {
        let exact_origin = 0.25 + rho.asin() / (2.0 * std::f64::consts::PI);
        let val = bivariate_normal_cdf(0.0, 0.0, rho).unwrap();
        assert!(
            (val - exact_origin).abs() < 1e-12,
            "bvn(0,0,{rho}) = {val}, exact = {exact_origin}"
        );
        let a = bivariate_normal_cdf(0.7, -0.4, rho).unwrap();
        let b = bivariate_normal_cdf(-0.4, 0.7, rho).unwrap();
        assert!((a - b).abs() < 1e-13);
        let refl = bivariate_normal_cdf(0.7, 0.4, -rho).unwrap();
        assert!((a + refl - normal_cdf(0.7)).abs() < 1e-12);
    }
    // Extreme opposite-sign near-collinear case must stay finite and exact (~0).
    let extreme_bvn = bivariate_normal_cdf(40.0, -40.0, 0.99).unwrap();
    assert!(extreme_bvn.is_finite() && extreme_bvn.abs() < 1e-14);

    // 5. BFGS minimization on 2D Rosenbrock function: minimum at (1, 1), f = 0.
    let bfgs = bfgs_minimize(
        &[-1.2, 1.0],
        |x| {
            let a = 1.0 - x[0];
            let b = x[1] - x[0] * x[0];
            let f = a * a + 100.0 * b * b;
            let g0 = -2.0 * a - 400.0 * x[0] * b;
            let g1 = 200.0 * b;
            Ok((f, vec![g0, g1]))
        },
        1e-11,
        500,
    )
    .unwrap();
    assert!((bfgs.x[0] - 1.0).abs() < 1e-9);
    assert!((bfgs.x[1] - 1.0).abs() < 1e-9);
    assert!(bfgs.value < 1e-18);

    // 6. Damped Newton-Raphson on nonlinear 2D system: x^2 + y^2 = 5, x * y = 2 -> (2, 1).
    let (nr_x, _iters) = newton_raphson_system(
        &[3.0, 0.5],
        |x| {
            let f = vec![x[0] * x[0] + x[1] * x[1] - 5.0, x[0] * x[1] - 2.0];
            let j = DenseMatrix::from_row_major(2, 2, vec![2.0 * x[0], 2.0 * x[1], x[1], x[0]])?;
            Ok((f, j))
        },
        1e-13,
        50,
    )
    .unwrap();
    assert!((nr_x[0] - 2.0).abs() < 1e-12);
    assert!((nr_x[1] - 1.0).abs() < 1e-12);

    // 7. Reorthogonalized Lanczos eigensolver on 12x12 discrete 1D Laplacian CSR matrix.
    // Exact eigenvalues: 2 - 2 cos(k * pi / 13) for k = 1..=12.
    let n_lap = 12usize;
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
    let max_exact = 2.0 - 2.0 * (12.0 * std::f64::consts::PI / 13.0).cos();
    let min_exact = 2.0 - 2.0 * (std::f64::consts::PI / 13.0).cos();
    assert!((evals[0] - max_exact).abs() < 1e-11);
    assert!((evals[evals.len() - 1] - min_exact).abs() < 1e-11);

    // 8. Adaptive Dormand-Prince RK45 on harmonic oscillator y'' = -y over [0, 2*pi].
    let rk = dormand_prince_rk45(
        |_t, y| Ok(vec![y[1], -y[0]]),
        0.0,
        2.0 * std::f64::consts::PI,
        &[1.0, 0.0],
        1e-11,
        1e-12,
        10_000,
    )
    .unwrap();
    let y_end = rk.states.last().unwrap();
    assert!((y_end[0] - 1.0).abs() < 1e-9);
    assert!(y_end[1].abs() < 1e-9);

    // 9. One-way CR1 cluster-robust OLS verification.
    let mut x_data = Vec::new();
    let mut y_data = Vec::new();
    let mut cl_ids = Vec::new();
    for g in 0..6usize {
        for j in 0..4usize {
            let xv = (g as f64) + 0.25 * (j as f64);
            let cluster_shock = if g % 2 == 0 { 0.4 } else { -0.4 };
            x_data.push(1.0);
            x_data.push(xv);
            y_data.push(1.5 + 2.0 * xv + cluster_shock);
            cl_ids.push(g);
        }
    }
    let xm = DenseMatrix::from_row_major(24, 2, x_data).unwrap();
    let cl_ols = ols_fit_clustered(&xm, &y_data, &cl_ids).unwrap();
    assert_eq!(cl_ols.num_clusters, 6);
    assert_eq!(cl_ols.df_cluster, 5);
    assert!((cl_ols.ols.coefficients[1] - 2.0).abs() < 0.2);
    assert!(cl_ols.cluster_se[0] > 0.0 && cl_ols.cluster_se[1] > 0.0);
    assert!(cl_ols.cluster_p_values[1] < 1e-4);
}

#[test]
fn school_choice_pareto_hospital_truncation_and_meta_regression() {
    // 1. Abdulkadiroglu & Sonmez (2003) school-choice Pareto efficiency verifier:
    // On the canonical 3x3 instance, TTC is student Pareto efficient while DPDA is Pareto dominated.
    let sc_mkt = Market::new(
        vec![1, 1, 1],
        vec![vec![1, 0, 2], vec![0, 1, 2], vec![0, 1, 2]],
        vec![vec![0, 2, 1], vec![1, 0, 2], vec![2, 0, 1]],
    )
    .unwrap();
    let ttc_sc = school_choice_ttc(&sc_mkt).unwrap();
    let dpda_sc = doctor_proposing_da(&sc_mkt).unwrap();
    assert!(verify_school_choice_pareto_efficiency(&sc_mkt, &ttc_sc.matching).unwrap());
    assert!(
        !verify_school_choice_pareto_efficiency(&sc_mkt, &dpda_sc.matching).unwrap(),
        "DPDA on A&S (2003) instance is Pareto dominated by s0/s1 trading seats"
    );

    // 2. Hospital-side strategic truncation (Kojima & Pathak, 2009) in Monte Carlo.
    let hosp_trunc_cfg = MonteCarloConfig {
        market_config: MarketGeneratorConfig {
            num_doctors: 30,
            num_hospitals: 10,
            total_slots: 30,
            doctor_list_len: 10,
            hospital_list_len: 30,
            doctor_common_weight: 0.2,
            hospital_common_weight: 0.2,
            ..MarketGeneratorConfig::default()
        },
        num_markets: 16,
        base_seed: 2026_9999,
        num_threads: 2,
        evaluate_truncation: true,
        truncation_side: TruncationSide::HospitalUnderDpda,
        truncation_retain_fraction: 0.7,
        truncation_sample_agents: 2,
        run_ttc_comparison: false,
    };
    let ht_rep = run_monte_carlo(&hosp_trunc_cfg).unwrap();
    assert_eq!(ht_rep.stability_pass_rate.rate, 1.0);
    assert!(ht_rep.truncation_gain_rate.unwrap().trials > 0);

    // 3. Bootstrap CI, paired difference test, and two-sample Fisher-Pitman permutation test.
    let x = vec![2.1, 2.5, 2.3, 2.8, 2.4, 2.6, 2.2, 2.7, 2.5, 2.9];
    let y = vec![1.0, 1.2, 1.1, 1.3, 1.0, 1.4, 1.1, 1.2, 1.3, 1.4];
    let boot = bootstrap_mean_ci(&x, 500, 12345).unwrap();
    assert!(boot.ci95_low < boot.point_estimate && boot.point_estimate < boot.ci95_high);
    assert!(boot.bootstrap_se > 0.0);

    let paired = paired_difference_test(&x, &y, 300, 1_000, 54321).unwrap();
    assert!(paired.mean_diff > 1.0);
    assert!(paired.analytic_p_value < 1e-6);
    assert!(paired.permutation_p_value < 0.01);

    let two_samp = two_sample_permutation_test(&x, &y, 1_000, 98765).unwrap();
    assert!(two_samp.diff_means > 1.0);
    assert!(two_samp.welch_p_value < 1e-6);
    assert!(two_samp.permutation_p_value < 0.01);

    // 4. Multi-regime market-thickness & core-collapse meta-regression (OLS + HC3 + CR1 cluster).
    let regime_specs = [
        (20usize, 20usize, 0.0_f64),
        (24, 20, 0.0),
        (30, 30, 0.3),
        (36, 30, 0.3),
        (40, 40, 0.6),
    ];
    let regimes: Vec<MonteCarloConfig> = regime_specs
        .iter()
        .enumerate()
        .map(|(i, &(n_doc, slots, alpha))| MonteCarloConfig {
            market_config: MarketGeneratorConfig {
                num_doctors: n_doc,
                num_hospitals: 10,
                total_slots: slots,
                doctor_list_len: 10,
                hospital_list_len: n_doc,
                doctor_common_weight: alpha,
                hospital_common_weight: alpha,
                ..MarketGeneratorConfig::default()
            },
            num_markets: 8,
            base_seed: 7000 + (i as u64),
            num_threads: 2,
            evaluate_truncation: false,
            run_ttc_comparison: false,
            ..MonteCarloConfig::default()
        })
        .collect();

    let meta = run_thickness_meta_regression(&regimes).unwrap();
    assert_eq!(meta.regime_reports.len(), 5);
    assert_eq!(meta.core_fraction_clustered.num_clusters, 5);
    assert_eq!(meta.core_fraction_clustered.df_cluster, 4);
    assert_eq!(meta.doctor_rank_ols.coefficients.len(), 4);
    assert!(meta.core_fraction_ols.r_squared.is_finite());
    assert!(meta
        .doctor_rank_clustered
        .cluster_se
        .iter()
        .all(|s| s.is_finite() && *s >= 0.0));

    // 5. Typed CsvStreamReader helpers.
    let typed_csv = "id,label,val\n10,Alpha,3.5\n20,Beta,7.25\n";
    let mut reader = CsvStreamReader::new(Cursor::new(typed_csv.as_bytes())).unwrap();
    let rec1 = reader.next_record().unwrap().unwrap();
    assert_eq!(reader.record_i64(&rec1, "id").unwrap(), 10);
    assert_eq!(reader.record_str(&rec1, "label").unwrap(), "Alpha");
    assert!((reader.record_f64(&rec1, "val").unwrap() - 3.5).abs() < 1e-14);
}

#[test]
fn parallel_bootstrap_and_sparse_workspace_invariance() {
    // 1. Parallel bootstrap path (num_resamples >= 4096) determinism & CI coverage.
    let vals: Vec<f64> = (1..=40).map(|i| i as f64).collect();
    let b1 = bootstrap_mean_ci(&vals, 4_500, 2026_4500).unwrap();
    let b2 = bootstrap_mean_ci(&vals, 4_500, 2026_4500).unwrap();
    assert_eq!(b1.point_estimate.to_bits(), b2.point_estimate.to_bits());
    assert_eq!(b1.bootstrap_se.to_bits(), b2.bootstrap_se.to_bits());
    assert_eq!(b1.ci95_low.to_bits(), b2.ci95_low.to_bits());
    assert_eq!(b1.ci95_high.to_bits(), b2.ci95_high.to_bits());
    assert!((b1.point_estimate - 20.5).abs() < 1e-13);
    assert!(b1.ci95_low < 20.5 && 20.5 < b1.ci95_high);

    // 2. Sparse CSR rank-table path inside MonteCarloWorkspace (N * M = 2.2M > 2.0M threshold).
    let sparse_cfg = MonteCarloConfig {
        market_config: MarketGeneratorConfig {
            num_doctors: 2_000,
            num_hospitals: 1_100,
            total_slots: 2_000,
            doctor_list_len: 10,
            hospital_list_len: 25,
            doctor_common_weight: 0.4,
            hospital_common_weight: 0.4,
            ..MarketGeneratorConfig::default()
        },
        num_markets: 4,
        base_seed: 2026_5555,
        num_threads: 1,
        evaluate_truncation: true,
        truncation_side: TruncationSide::DoctorUnderHpda,
        truncation_retain_fraction: 0.7,
        truncation_sample_agents: 2,
        run_ttc_comparison: true,
    };
    let s1 = run_monte_carlo(&sparse_cfg).unwrap();
    let mut sparse_cfg_2t = sparse_cfg.clone();
    sparse_cfg_2t.num_threads = 2;
    let s2 = run_monte_carlo(&sparse_cfg_2t).unwrap();

    assert_eq!(s1.stability_pass_rate.rate, 1.0);
    assert_eq!(s2.stability_pass_rate.rate, 1.0);
    assert_eq!(
        s1.dpda_doctor_rank.mean.to_bits(),
        s2.dpda_doctor_rank.mean.to_bits()
    );
    assert_eq!(
        s1.hpda_doctor_rank.mean.to_bits(),
        s2.hpda_doctor_rank.mean.to_bits()
    );
    assert_eq!(
        s1.ttc_doctor_rank.unwrap().mean.to_bits(),
        s2.ttc_doctor_rank.unwrap().mean.to_bits()
    );
}
