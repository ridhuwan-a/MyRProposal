# 3-Round Grant Review Committee Scorecard

## Overall Score Progression

| Round | Overall Weighted Score (/100) | Delta | Panel Verdict | Target Draft Produced |
| :---: | :---: | :---: | :--- | :--- |
| **Round 1** | **78.60** | `—` | Major Revisions | `proposal_v2.md` |
| **Round 2** | **87.40** | `+8.80` | Minor Revisions | `proposal_v3.md` |
| **Round 3** | **94.00** | `+6.60` | Fundable as is | `proposal_final.md` |

---

## Round 1 Breakdown (`78.60/100` — Major Revisions)

| Criterion | Weight | Score (/100) |
| :--- | :---: | :---: |
| Scientific Merit, Originality & Novelty | 20.0 | 82.0 |
| Alignment with National Strategic Priorities | 20.0 | 85.0 |
| Feasibility, Methodology & Risk Governance | 20.0 | 74.0 |
| Deliverables, Return of Value (ROV) & Impact | 20.0 | 80.0 |
| Track Record, Mentorship & Collaborative Commitment | 20.0 | 72.0 |

### Applied Revisions After Round 1
- Resolved project duration metadata inconsistency by deleting '2 or 3 years (24 or 36 months)' and standardizing unequivocally on '36 Months (3 Years)'.
- Added a dedicated Mandatory Patent Search Sub-section 2.1 (Lampiran J compliance) detailing exact search strings, queried patent databases (MyIPO, WIPO PATENTSCOPE, Google Patents/USPTO), identified prior art patents, and explicit novelty differentiation for the Algorithmic Shariah Governance (ASG) engine.
- Deepened the Shariah contractual mechanics in Section 5 (Phase 2) to eliminate 'safqatan fi safqah' (two contingent contracts in one) by structuring an unbundled sequential state machine: Contract 1 as Bay' al-Salam forward financing, Contract 2 as a separate unilateral Wakalah agency for crop liquidation, and an oracle-driven non-punitive rescheduling / 'Ibra rebate mechanism conforming to BNM SAC and AAOIFI standards. Added illustrative Solidity smart contract code snippet demonstrating this state machine.
- Added statistical power calculation justification in Section 5 (Phase 1) using G*Power 3.1, proving that N=450 (Kedah n=180, Kelantan n=150, Terengganu n=120) satisfies minimum sample requirements (N=384 needed for OR=1.45, power=0.85, alpha=0.05) with 15% attrition buffer and robust subgroup power (>0.80) across paddy and horticultural farming typologies.
- Specified the exact IP filing categories in Section 6 (Milestone M4) and Section 7 as a formal Utility Innovation Patent Application and Software Copyright Registration lodged with MyIPO.
- Explicitly named partner agricultural cooperatives (PPK Pendang, PPK Pasir Puteh, FAMA Agro-Trade Centre Kuala Terengganu), documented their formal Letter of Intent (LOI) resource commitments, and articulated the distinct research roles of the Principal Investigator, Co-Investigators, and Senior Academic Mentor (Gred Khas C / Full Professor).
- Expanded Section 7 with a structured 3-Year Post-Completion Return of Value (ROV) Tracking Plan across Months 37–72, detailing baseline and target metrics for loan origination latency, underwriting cost reduction, credit approval rate expansion, non-performing financing (NPF) reduction, and farm income parity.
- Maintained strict citation guardrails, citing only approved BibTeX keys without inventing unverified literature citations.

---

## Round 2 Breakdown (`87.40/100` — Minor Revisions)

| Criterion | Weight | Score (/100) |
| :--- | :---: | :---: |
| Scientific Merit, Originality & Novelty | 20.0 | 88.0 |
| Alignment with National Strategic Priorities | 20.0 | 90.0 |
| Feasibility, Methodology & Risk Governance | 20.0 | 85.0 |
| Deliverables, Return of Value (ROV) & Impact | 20.0 | 88.0 |
| Track Record, Mentorship & Collaborative Commitment | 20.0 | 86.0 |

### Applied Revisions After Round 2
- Formalized the econometric identification pipeline in Section 5 (Phase 3) by specifying a 4-step Propensity Score Matching paired with Difference-in-Differences (PSM-DiD) model, defining the logit propensity score equation, caliper matching radius (r=0.02), covariate balancing criteria (SMD < 0.10), and panel fixed-effects DiD regression specification.
- Formulated a dual-validation consensus threshold protocol in Section 5 (Phase 2 - Oracle Layer) reconciling Chainlink remote sensing telemetry (NDVI/CHIRPS) with hashed cooperative warehouse receipts, including a Byzantine fallback multi-signature committee (3-of-4 threshold) and programmatic proportional partial delivery settlement logic in Solidity.
- Explicitly integrated national strategic mandates into Section 1 (Executive Summary) and Section 3 (Problem Statement), linking research objectives to the Rancangan Malaysia Ke-13 (RMK-13) Mega Trends on Food Security and Climate Resilience and the Pelan Transformasi Koperasi Malaysia (RPTM 2026–2035) cooperative digitization blueprint.
- Incorporated a comprehensive Senior Academic Mentor quarterly oversight cadence table within Work Package 4 (Section 6) detailing supervisory focus, milestone deliverables, Shariah vetting, and early-career investigator mentorship across Q1 through Q12.
- Explicitly codified the mandatory deposit of all project completion reports, digital schemas, policy white papers, and corporate impact video into the university institutional repository (e-Prints/IR) and KPT portal within 6 months of grant close in Milestone M6 and Section 7.
- Enhanced the credit scoring mathematical formulation in Section 5 (Phase 1) by articulating an objective loss function that explicitly orthogonalizes idiosyncratic farmer behavioral traits from systemic covariate agro-climatic shocks via a regularized covariance penalty term.

---

## Round 3 Breakdown (`94.00/100` — Fundable as is)

| Criterion | Weight | Score (/100) |
| :--- | :---: | :---: |
| Scientific Merit, Originality & Novelty | 20.0 | 94.0 |
| Alignment with National Strategic Priorities | 20.0 | 95.0 |
| Feasibility, Methodology & Risk Governance | 20.0 | 93.0 |
| Deliverables, Return of Value (ROV) & Impact | 20.0 | 95.0 |
| Track Record, Mentorship & Collaborative Commitment | 20.0 | 93.0 |

### Applied Revisions After Round 3
- Updated Section 6 ('Formal Partner Agricultural Cooperatives & Letter of Intent (LOI) Commitments') to explicitly require that during pre-award contracting, the signed Letters of Intent (LOIs) from PPK Pendang, PPK Pasir Puteh, and FAMA Terengganu are accompanied by formal institutional endorsement letters officially signed and stamped by the respective State Cooperative Directors (Pengarah SKM / Lembaga Pertubuhan Peladang Negeri Kedah, Kelantan, and Terengganu).
- Updated Section 5 ('Ethics, Data Governance, and Risk Management'), Section 6 Work Package 1, and Milestone M1 to confirm that formal institutional ethics clearance documentation will be lodged with the University Human Research Ethics Committee immediately upon grant award disbursement in Month 1, preventing any administrative slippage in the field survey timeline.
- Verified and maintained strict compliance with the ALLOWED_BIBTEX_KEYS citation whitelist across all proposal sections, ensuring zero unverified or hallucinated citations.
- Preserved complete proposal integrity including full section numbering (1–9), Mermaid diagrams, Gantt charts, RQ-RO-Methodology alignment matrix, Solidity smart contract code block, and budget breakdown strictly under the RM250,000.00 GET ceiling.
