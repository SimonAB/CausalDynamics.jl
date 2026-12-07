using CausalDynamics
using Graphs
using Test

struct _UnimplementedDummyCertificate <: AbstractCausalCertificate end

struct _InvalidPCHCertificate <: AbstractCausalCertificate end
CausalDynamics.is_certified(::_InvalidPCHCertificate) = true
CausalDynamics.pch_level(::_InvalidPCHCertificate) = :L99
CausalDynamics.stratum_role(::_InvalidPCHCertificate) = :structural
CausalDynamics.certificate_status(::_InvalidPCHCertificate) = :ok
CausalDynamics.certificate_assumptions(::_InvalidPCHCertificate) = String[]

@testset "AbstractCausalCertificate protocol" begin
    @testset "IdentificationResult variants" begin
        # Static identifiable total effect -> :L2, :structural
        g = DiGraph(3)
        add_edge!(g, 1, 2) # Z -> A
        add_edge!(g, 1, 3) # Z -> Y
        add_edge!(g, 2, 3) # A -> Y
        names = [:Z, :A, :Y]

        id_ok = identify(g, TotalEffectQuery(:A, :Y); node_names = names)
        @test id_ok isa AbstractCausalCertificate
        @test is_certified(id_ok) === true
        @test pch_level(id_ok) === :L2
        @test stratum_role(id_ok) === :structural
        @test certificate_status(id_ok) === :identified
        @test certificate_assumptions(id_ok) == ["no_unmeasured_confounding", "correct_graph"]

        # Unidentified total effect (Y -> A)
        g_rev = DiGraph(2)
        add_edge!(g_rev, 2, 1)
        id_fail = identify(g_rev, TotalEffectQuery(:A, :Y); node_names = [:A, :Y])
        @test id_fail isa AbstractCausalCertificate
        @test is_certified(id_fail) === false
        @test pch_level(id_fail) === :L2
        @test stratum_role(id_fail) === :structural
        @test certificate_status(id_fail) === :not_identified_by_procedure

        # Natural mediation -> :L3
        g_med = DiGraph(3)
        add_edge!(g_med, 1, 2) # A -> M
        add_edge!(g_med, 2, 3) # M -> Y
        add_edge!(g_med, 1, 3) # A -> Y
        id_nat = identify(
            g_med,
            MediationQuery(:A, :Y, [:M]; effect_kind = :natural);
            node_names = [:A, :M, :Y],
        )
        @test id_nat isa AbstractCausalCertificate
        @test is_certified(id_nat) === true
        @test pch_level(id_nat) === :L3
        @test stratum_role(id_nat) === :structural
        @test certificate_status(id_nat) === :identified
        @test "no_intermediate_confounding" in certificate_assumptions(id_nat)

        # Interventional mediation -> :L2
        id_int = identify(
            g_med,
            MediationQuery(:A, :Y, [:M]; effect_kind = :interventional);
            node_names = [:A, :M, :Y],
        )
        @test pch_level(id_int) === :L2
        @test is_certified(id_int) === true

        # Temporal unrolled query -> :L2, :dynamical
        tspec = TemporalDAGSpec(;
            nodes = [
                TemporalNodeSpec(:A; temporal_support = PointwiseSupport()),
                TemporalNodeSpec(:Y; temporal_support = PointwiseSupport()),
            ],
            edges = [LaggedEdge(:A, :Y, 0), LaggedEdge(:Y, :A, 1)],
        )
        u = unroll_temporal_dag(tspec, 2)
        id_temp = identify(u, TemporalEffectQuery(:A, :Y, 0, 1))
        @test id_temp isa AbstractCausalCertificate
        @test is_certified(id_temp) === true
        @test pch_level(id_temp) === :L2
        @test stratum_role(id_temp) === :dynamical
        @test certificate_status(id_temp) === :identified
        @test "correct_lag_structure" in certificate_assumptions(id_temp)

        # IdentificationResult with attached MissingnessCertificate merges assumptions
        id_with_miss = identify(
            g, TotalEffectQuery(:A, :Y);
            node_names = names,
            missingness = MissingnessSpec(:Y; regime = :mar, conditioning_set = [:Z]),
        )
        @test is_certified(id_with_miss) === true
        @test "mar" in certificate_assumptions(id_with_miss)
    end

    @testset "MissingnessCertificate" begin
        m_mcar = certify_missingness(MissingnessSpec(:Y; regime = :mcar))
        @test m_mcar isa AbstractCausalCertificate
        @test is_certified(m_mcar) === true
        @test pch_level(m_mcar) === :L2
        @test stratum_role(m_mcar) === :structural_observable
        @test certificate_status(m_mcar) === :identified
        @test certificate_assumptions(m_mcar) == ["mcar"]

        m_mar_bad = certify_missingness(MissingnessSpec(:Y; regime = :mar))
        @test is_certified(m_mar_bad) === false
        @test certificate_status(m_mar_bad) === :unidentified
        @test certificate_assumptions(m_mar_bad) == ["mar"]

        m_mnar = certify_missingness(MissingnessSpec(:Y; regime = :mnar))
        @test is_certified(m_mnar) === false
        @test pch_level(m_mnar) === :L2
        @test stratum_role(m_mnar) === :structural_observable
        @test certificate_status(m_mnar) === :unidentified
        @test certificate_assumptions(m_mnar) == ["mnar"]
    end

    @testset "SelectionCertificate" begin
        # Unadjusted recoverable: A -> Y, W -> S (independent of Y)
        g1 = DiGraph(4)
        add_edge!(g1, 1, 2) # A -> Y
        add_edge!(g1, 3, 4) # W -> S
        s_unadj = certify_selection(g1, [:A, :Y, :W, :S], :A, :Y, [:S])
        @test s_unadj isa AbstractCausalCertificate
        @test is_certified(s_unadj) === true
        @test pch_level(s_unadj) === :L2
        @test stratum_role(s_unadj) === :structural_observable
        @test certificate_status(s_unadj) === :recoverable_unadjusted
        @test "selection_independent_given_treatment" in certificate_assumptions(s_unadj)

        # Adjusted recoverable: W -> Y, W -> S, A -> Y
        g2 = DiGraph(4)
        add_edge!(g2, 1, 2) # A -> Y
        add_edge!(g2, 3, 2) # W -> Y
        add_edge!(g2, 3, 4) # W -> S
        s_adj = certify_selection(g2, [:A, :Y, :W, :S], :A, :Y, [:S]; adjustment = [:W])
        @test is_certified(s_adj) === true
        @test certificate_status(s_adj) === :recoverable_adjusted
        @test "selection_adjustment_set:W" in certificate_assumptions(s_adj)

        # Selection biased: Y -> S
        g3 = DiGraph(3)
        add_edge!(g3, 1, 2) # A -> Y
        add_edge!(g3, 2, 3) # Y -> S
        s_bias = certify_selection(g3, [:A, :Y, :S], :A, :Y, [:S])
        @test is_certified(s_bias) === false
        @test certificate_status(s_bias) === :selection_biased
        @test "selection_bias_present" in certificate_assumptions(s_bias)

        # Missing selection node
        s_miss = certify_selection(g3, [:A, :Y, :S], :A, :Y, [:S_absent])
        @test is_certified(s_miss) === false
        @test certificate_status(s_miss) === :missing_nodes
        @test certificate_assumptions(s_miss) == ["selection_nodes_not_in_graph"]
    end

    @testset "RepresentationCertificate" begin
        enc = X -> X[:, 1:2]
        spec_m = RepresentationSpec(:spectrum, [:z1, :z2], enc; role = :measurement)
        cert_m = representation_certificate(spec_m)
        @test cert_m isa RepresentationCertificate
        @test cert_m isa AbstractCausalCertificate
        @test is_certified(cert_m) === true
        @test pch_level(cert_m) === :L1
        @test stratum_role(cert_m) === :structural_observable
        @test certificate_status(cert_m) === :recorded
        @test "representation_measurement" in certificate_assumptions(cert_m)
        @test cert_m == representation_certificate(spec_m)
        @test hash(cert_m) == hash(representation_certificate(spec_m))

        spec_d = RepresentationSpec(:image, [:z1], X -> X[:, 1:1]; role = :definitional)
        cert_d = representation_certificate(spec_d)
        @test is_certified(cert_d) === true
        @test pch_level(cert_d) === :L1
        @test "representation_definitional" in certificate_assumptions(cert_d)
    end

    @testset "ConstraintCertificate" begin
        cspec = StructuralConstraintSpec(
            :viable_dose,
            [:A];
            kind = :feasibility,
            claim = "Dose remains physically deliverable.",
        )
        ccert = constraint_certificate(cspec)
        @test ccert isa ConstraintCertificate
        @test ccert isa AbstractCausalCertificate
        @test is_certified(ccert) === true
        @test pch_level(ccert) === :L2
        @test stratum_role(ccert) === :structural
        @test certificate_status(ccert) === :declared_assumption
        @test certificate_assumptions(ccert) == [
            "declared_assumption:feasibility:viable_dose",
            "Dose remains physically deliverable.",
        ]
        @test ccert == constraint_certificate(cspec)
        @test hash(ccert) == hash(constraint_certificate(cspec))
    end

    @testset "audit_certificate_chain" begin
        g = DiGraph(4)
        add_edge!(g, 1, 2) # W -> A
        add_edge!(g, 1, 3) # W -> M
        add_edge!(g, 1, 4) # W -> Y
        add_edge!(g, 2, 3) # A -> M
        add_edge!(g, 3, 4) # M -> Y
        add_edge!(g, 2, 4) # A -> Y
        names = [:W, :A, :M, :Y]

        rep_cert = representation_certificate(
            RepresentationSpec(:assay, [:M], X -> X[:, 1:1]; role = :definitional),
        )
        const_cert = constraint_certificate(
            StructuralConstraintSpec(:inv_m, [:M]; kind = :invariance, claim = "Assay calibration invariant."),
        )
        id_nat = identify(g, MediationQuery(:A, :Y, [:M]; effect_kind = :natural); node_names = names)
        miss_ok = certify_missingness(MissingnessSpec(:Y; regime = :mar, conditioning_set = [:W]))

        g_sel = DiGraph(4)
        add_edge!(g_sel, 1, 2) # A -> Y
        add_edge!(g_sel, 3, 2) # W -> Y
        add_edge!(g_sel, 3, 4) # W -> S
        sel_ok = certify_selection(g_sel, [:A, :Y, :W, :S], :A, :Y, [:S]; adjustment = [:W])

        chain_vec = AbstractCausalCertificate[rep_cert, const_cert, id_nat, miss_ok, sel_ok]
        audit_v = audit_certificate_chain(chain_vec)
        audit_va = audit_certificate_chain(rep_cert, const_cert, id_nat, miss_ok, sel_ok)
        @test audit_v == audit_va

        @test audit_v.all_certified === true
        @test audit_v.highest_pch === :L3
        @test audit_v.strata == [
            :structural_observable,
            :structural,
            :structural,
            :structural_observable,
            :structural_observable,
        ]
        @test audit_v.statuses == [
            :recorded,
            :declared_assumption,
            :identified,
            :identified,
            :recoverable_adjusted,
        ]
        @test isempty(audit_v.failing)
        @test length(audit_v.assumptions) == length(unique(audit_v.assumptions))
        @test "correct_graph" in audit_v.assumptions
        @test "no_intermediate_confounding" in audit_v.assumptions
        @test "mar" in audit_v.assumptions

        # L1-only chain -> highest_pch == :L1
        audit_l1 = audit_certificate_chain(rep_cert)
        @test audit_l1.all_certified === true
        @test audit_l1.highest_pch === :L1

        # L1 + L2 chain -> highest_pch == :L2
        audit_l2 = audit_certificate_chain(rep_cert, miss_ok, sel_ok)
        @test audit_l2.all_certified === true
        @test audit_l2.highest_pch === :L2

        # Chain with failing missingness and selection certificates
        miss_fail = certify_missingness(MissingnessSpec(:Y; regime = :mnar))
        sel_fail = certify_selection(g_sel, [:A, :Y, :W, :S], :A, :Y, [:S])
        audit_fail = audit_certificate_chain(rep_cert, miss_fail, const_cert, sel_fail)
        @test audit_fail.all_certified === false
        @test audit_fail.failing == [2, 4]
        @test audit_fail.highest_pch === :L2
        @test audit_fail.statuses[audit_fail.failing] == [:unidentified, :selection_biased]

        # Empty chain
        audit_empty_vec = audit_certificate_chain(AbstractCausalCertificate[])
        audit_empty_va = audit_certificate_chain()
        @test audit_empty_vec == audit_empty_va
        @test audit_empty_vec.all_certified === false
        @test audit_empty_vec.highest_pch === :none
        @test isempty(audit_empty_vec.strata)
        @test isempty(audit_empty_vec.statuses)
        @test isempty(audit_empty_vec.failing)
        @test isempty(audit_empty_vec.assumptions)

        # Error guards
        dummy = _UnimplementedDummyCertificate()
        @test_throws ErrorException is_certified(dummy)
        @test_throws ErrorException pch_level(dummy)
        @test_throws ErrorException stratum_role(dummy)
        @test_throws ErrorException certificate_status(dummy)
        @test_throws ErrorException certificate_assumptions(dummy)
        @test_throws ArgumentError audit_certificate_chain(_InvalidPCHCertificate())
    end
end
