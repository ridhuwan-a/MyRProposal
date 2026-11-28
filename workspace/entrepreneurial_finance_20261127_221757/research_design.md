# Research Architecture & Design — Algorithmic Alternative Credit Scoring and Smart-Contract Shariah Micro-Financing Architecture for Underserved Rural Agri-Entrepreneurs

**Grant Scheme:** Geran Penyelidikan Eksploratori dan Transformatif (GET) (Jabatan Pendidikan Tinggi (JPT), Kementerian Pendidikan Tinggi (KPT) Malaysia)  
**Project Duration:** 2 or 3 years (24 or 36 months)  
**Budget Ceiling:** RM250,000.00  

---

## 1. Problem Statement

Smallholder and rural agro-entrepreneurs in Malaysia face persistent institutional credit rationing and financial exclusion due to conventional collateral deficits, undocumented cash transactions, and absent formal credit footprints \cite{lin2019rural, thakur2026mapping}. Although alternative credit scoring frameworks powered by machine learning offer a viable mechanism to evaluate unbanked borrowers \cite{njuguna2021poster, olajide2025machine, simumba2018alternative}, prevailing credit risk models remain calibrated on urban consumer consumption profiles and static financial histories, suffering severe predictive drift and failure when applied to seasonal, phenologically dependent agricultural production cycles \cite{kumar2026fintech, muriithi2023scalable}. Concurrently, existing Islamic rural microfinance institutions (such as Baitul Maal wat Tamwil and rural credit cooperatives) depend heavily on rigid debt-based Murabahah instruments \cite{fadlun2025accessibility, shah2024islamic}, which suffer from prohibitive physical asset verification costs, operational monitoring overhead, and reputational frictions during crop-failure default events \cite{firdaus2024management, sugihyanto2024reputational, syauqi2023management, maulidizen2019implementation}. Although decentralized ledgers and smart contracts have demonstrated potential for programmatic execution and transaction cost reduction across Islamic capital markets \cite{wardani2025implementation, abdurrauf2026crowdfunding, cahyani2025integration, uula2025smart}, there is an absence of validated, functioning proof-of-concept architectures that interconnect dynamic multi-dimensional agrarian credit scoring (combining psychometrics, farm-gate cash-flow surrogates, and telemetry) with automated Algorithmic Shariah Governance (ASG) protocols for micro-financing \cite{zulkarnaen2025shariah, katterbauer2022innovative, hasanah2026blockchain}. Without an integrated, data-driven credit risk engine linked to self-executing Shariah smart micro-contracts, smallholder agri-producers remain locked out of formal liquidity, severely impeding high-growth high-value agriculture and rural economic resilience.

## 2. Research Questions (RQs)

- **RQ1:** How can multi-dimensional agrarian data streams—comprising smallholder psychometric profiles, farm-gate cash-flow proxies, and micro-climate telemetry—be formulated into a seasonally synchronized alternative credit scoring algorithm that minimizes default misclassification for collateral-deficient rural agri-entrepreneurs?
- **RQ2:** How can an Algorithmic Shariah Governance (ASG) smart-contract protocol be architected using a hybrid Salam-Murabahah micro-equity structure to eliminate manual verification overhead and automate dynamic, Shariah-compliant contractual rescheduling during harvest disruptions?
- **RQ3:** What is the technical feasibility, predictive accuracy, and socioeconomic return of value (ROV) of an integrated alternative credit scoring and smart-contract micro-financing proof-of-concept engine when deployed within rural agricultural cooperative environments?

## 3. Research Objectives (ROs)

- **RO1** *(maps to RQ1)*: To formulate and calibrate a seasonally synchronized alternative credit scoring model integrating psychometric assessment traits, farm-gate transaction surrogates, and agro-climatic telemetry to predict default risk among rural smallholders.
- **RO2** *(maps to RQ2)*: To design and program an Algorithmic Shariah Governance (ASG) smart-contract execution engine executing hybrid Salam-Murabahah micro-financing contracts with programmatic verification and dynamic default-rescheduling logic.
- **RO3** *(maps to RQ3)*: To empirically validate the integrated alternative credit scoring and smart-contract micro-financing architecture through hardware-in-the-loop pilot simulations and rural cooperative testbeds to evaluate predictive precision, operational cost reductions, and socioeconomic impact.

## 4. RQ–RO–Method Alignment Matrix

| RQ | RO | Data Source / Sample | Method & Analysis | Expected Output |
| :---: | :---: | :--- | :--- | :--- |
| **RQ1** | **RO1** | Empirical survey of 450 rural smallholder agri-entrepreneurs across northern and east-coast agricultural corridors of Peninsular Malaysia (Kedah, Kelantan, Terengganu), supplemented by historical cooperative repayment records, farm-gate cash vouchers, and open-source satellite micro-climate telemetry. | Supervised ensemble machine learning (Extreme Gradient Boosting / XGBoost, LightGBM, and Random Forest) paired with recursive feature elimination, psychometric psychographic factor analysis, and synthetic minority oversampling (SMOTE) to handle class imbalance, evaluated via AUC-ROC, F1-score, and Brier score. | A calibrated Agrarian Alternative Credit Scoring (AACS) algorithm and feature importance baseline tailored for collateral-deficient agro-producers, documented in high-impact Scopus/WoS indexed manuscripts. |
| **RQ2** | **RO2** | Formal Shariah compliance parameters and juristic rulings from Bank Negara Malaysia (BNM) Shariah Advisory Council, Islamic cooperative standard operating procedures, and simulated commodity delivery transaction feeds. | Smart-contract domain-specific modeling using Solidity on an enterprise permissioned blockchain testbed (Hyperledger Besu / Ethereum Virtual Machine), incorporating decentralized oracle connectors (Chainlink protocol) and formal verification of contract logic against Algorithmic Shariah Governance (ASG) constraints. | A fully compiled and formally verified Algorithmic Shariah Governance (ASG) smart-contract suite executing automated hybrid Salam-Murabahah financing and dynamic restructuring, submitted for Intellectual Property (IP) copyright/utility innovation filing. |
| **RQ3** | **RO3** | Experimental pilot transaction dataset from 3 partner rural agro-financing cooperatives, involving back-tested historical portfolios (n=1,200 loans) and 50 live micro-enterprise pilot transactions over two agricultural production cycles. | Quasi-experimental field benchmarking, stress testing against simulated covariate climate shocks, transaction throughput (TPS) and gas-cost latency benchmarking, alongside econometric Return of Value (ROV) difference-in-differences impact evaluation. | TRL 3 validated proof-of-concept decision engine, an endorsed Technical Policy White Paper for KUSKOP and KPKM, project corporate impact video, and full postgraduate research completions. |

## 5. Research Methodology

### 5.1 Overview & Research Paradigm
This research adopts a Transformative Design Science Research (DSR) paradigm integrated with pragmatic empirical econometrics to advance an end-to-end financial technology architecture from TRL 2 (formulation of technological concept) to TRL 3 (experimental proof-of-concept validation). Operating over 36 months, the project unfolds across three tightly interlinked phases: Phase 1 establishes the empirical psychometric and non-financial telemetry credit scoring pipeline (RO1); Phase 2 architects and formally verifies the Algorithmic Shariah Governance (ASG) hybrid smart-contract execution engine (RO2); and Phase 3 integrates, deploys, and stress-tests the unified decision engine within partner rural agricultural cooperative environments (RO3). The operational logic synthesizes empirical behavioral finance \cite{chepkoech2019understanding, nyarko2022smallholder}, predictive machine learning \cite{olajide2025machine, novak1999application}, and decentralized legal engineering \cite{zulkarnaen2025shariah, cahyani2025integration}.

### 5.2 Sampling & Data Collection
A stratified multi-stage purposive sampling framework will recruit 450 smallholder agri-entrepreneurs cultivating high-value crops (paddy, vegetables, and tropical fruits) in Kedah, Kelantan, and Terengganu, identified via rural agricultural cooperatives under the Federal Agricultural Marketing Authority (FAMA) and Pertubuhan Peladang Kawasan (PPK). Inclusion criteria mandate at least two consecutive harvest seasons of operational history and current classification as unbanked or credit-rationed \cite{thakur2026mapping, lin2019rural}. Primary data collection incorporates: (1) an 80-item validated psychometric instrument capturing entrepreneurial orientation, risk tolerance, conscientiousness, and debt repayment morality \cite{chepkoech2019understanding, nyarko2022smallholder}; (2) digitalized farm-gate cash-flow proxies (fertilizer purchasing logs, grain delivery dockets, cooperative utility records) \cite{simumba2018alternative, muriithi2023scalable}; and (3) remote-sensing vegetation index (NDVI) and localized rainfall precipitation telemetry from open-access earth observation feeds to capture phenological shock vulnerabilities \cite{kumar2026fintech, ojo2024climate}.

### 5.3 Instruments, Variables & System Architecture
The technological architecture comprises three interconnected functional layers: (1) Data Ingestion and Feature Store: Ingests unstructured psychometric scores, agrarian cash-flow proxies, and climate telemetry, applying feature transformation and seasonal adjustment filters; (2) Algorithmic Credit Risk Engine: Evaluates default probability through an ensemble scoring model calibrated to agrarian cash-flow seasonality, outputting a dynamic creditworthiness score and optimal financing limit; and (3) Algorithmic Shariah Governance (ASG) Smart-Contract Layer: Implemented in Solidity on a permissioned Hyperledger Besu EVM-compatible distributed ledger \cite{wardani2025implementation, hasanah2026blockchain}. The smart contracts encode a hybrid Salam-Murabahah micro-equity structure \cite{pramita2024islamic, shah2024islamic}. Under normal operations, advance disbursement occurs under Bay' al-Salam against verified delivery milestones via Chainlink oracles; if weather or price telemetry signals severe exogenous shock, the contract triggers automated non-punitive debt restructuring and grace-period extensions adhering strictly to AAOIFI and BNM Shariah standards \cite{maulidizen2019implementation, zulkarnaen2025shariah}.

### 5.4 Analytical, Econometric & Computational Techniques
Empirical model training utilizes extreme gradient boosting (XGBoost), LightGBM, and Random Forest algorithms, benchmarked against recursive partitioning \cite{novak1999application} and standard logistic regression baselines \cite{olajide2025machine}. Given severe class imbalance in rural default records, Synthetic Minority Over-sampling Technique (SMOTE) and cost-sensitive loss functions will be applied. Model discrimination and calibration will be evaluated using AUC-ROC, Precision-Recall AUC, F1-score, and Brier score. Smart-contract logic will undergo formal mathematical verification using Mythril and Slither security analyzers to eliminate re-entrancy bugs and gas inefficiencies. System-level validation under RO3 applies stress testing with simulated historical climate anomalies \cite{shikuku2017smallholder} and quasi-experimental econometric difference-in-differences (DiD) modeling to evaluate reduction in institutional operational costs, default rates, and loan processing turnaround time compared to traditional manual Murabahah financing \cite{firdaus2024management, sugihyanto2024reputational}.

### 5.5 Ethical & Governance Considerations
The research protocol will undergo institutional ethics clearance through the University Human Research Ethics Committee. Informed consent protocols will be administered in Bahasa Malaysia, guaranteeing participant anonymity and voluntary participation. Data governance strictly complies with the Malaysian Personal Data Protection Act 2010 (PDPA) and Shariah data privacy norms. All on-chain smart-contract transactions will utilize hashed cryptographic pseudo-identifiers to prevent public disclosure of proprietary farm revenues, while off-chain psychometric databases will be encrypted using AES-256 protocols on secured cloud servers.

### 5.6 Risk Assessment & Mitigation
Three primary risks are governed under this architecture: (1) Technical Oracle Failure and Connectivity Latency: In rural areas with unstable telecommunications, offline edge caching and multi-source oracle aggregation (combining satellite indices with cooperative agent verifications) prevent false triggers \cite{katterbauer2022innovative}; (2) Algorithmic Bias and Shariah Non-Compliance Risk: Mitigated through continuous oversight by a dual-competency technical and Shariah Advisory Committee ensuring ASG scripts do not violate rules on Gharar, Riba, or unjust enrichment \cite{zulkarnaen2025shariah, abdurrauf2026crowdfunding}; and (3) Smallholder Adoption Aversion: Overcome through direct co-design workshops with rural cooperative managers and user-friendly mobile dashboard interfaces designed in localized Bahasa Malaysia.

## 6. Methodological Workflow Diagram

```mermaid
flowchart TD
    A["Rural Agri-Entrepreneurs & Agro-Cooperatives"] --> B["Primary Data Ingestion: Psychometrics, Cash-Flow Vouchers & Climate Telemetry"]
    B --> C["Phase 1: Feature Transformation & Preprocessing"]
    C --> D["Phase 1: Agrarian Alternative Credit Scoring Engine (XGBoost / LightGBM)"]
    D --> E["Dynamic Credit Risk Score & Micro-Financing Limit"]
    E --> F["Phase 2: Decentralized Oracle Middleware (Chainlink Integration)"]
    F --> G["Phase 2: Algorithmic Shariah Governance (ASG) Smart-Contract Layer"]
    G --> H{"Automated Execution Rules: Salam Advance Disbursement"}
    H -->|"Normal Harvest Delivery"| I["Murabahah Liquidation & Surplus Distribution to Cooperative"]
    H -->|"Climate / Market Shock Detected"| J["Programmatic Non-Punitive Rescheduling & Restructuring"]
    I --> K["Phase 3: Integrated TRL 3 Proof-of-Concept Decision Platform"]
    J --> K
    K --> L["Mandatory IP Filing: ASG Micro-Financing Architecture"]
    K --> M["Indexed Scopus / WoS Publications & PhD Talent Completion"]
    K --> N["Technical Policy White Paper Endorsed by KUSKOP / KPKM"]
```

## 7. Project Schedule, Gantt Timeline & Milestones

```mermaid
gantt
    title GET Grant Project Schedule - Algorithmic Shariah Micro-Financing Architecture (36 Months)
    dateFormat YYYY-MM-DD
    section WP1 Empirical Credit Scoring
    Instrument Design & Ethics Clearance       :done,    wp1_1, 2026-01-01, 2026-06-30
    Field Survey & Agrarian Data Harvesting    :active,  wp1_2, 2026-07-01, 2026-12-31
    ML Model Calibration & Validation          :         wp1_3, 2027-01-01, 2027-06-30
    section WP2 Smart Contract & ASG
    ASG Protocol Design & Shariah Verification :         wp2_1, 2026-10-01, 2027-03-31
    Smart-Contract Engineering (Besu/Solidity) :         wp2_2, 2027-04-01, 2027-09-30
    Oracle Middleware & Security Audits        :         wp2_3, 2027-10-01, 2028-03-31
    section WP3 Integration & Pilot Testing
    System Prototype Integration               :         wp3_1, 2027-10-01, 2028-03-31
    Cooperative Pilot Deployment & Stress Test :         wp3_2, 2028-04-01, 2028-09-30
    Impact Econometric Evaluation & ROV        :         wp3_3, 2028-07-01, 2028-12-31
    section WP4 Deliverables & Governance
    Milestone M1 Approval                      :milestone, m1, 2026-06-30, 0d
    Milestone M2 - Scopus Paper 1 Submission    :milestone, m2, 2026-12-31, 0d
    Milestone M3 - TRL 2 Framework Validated    :milestone, m3, 2027-06-30, 0d
    Milestone M4 - Mandatory IP Filing          :milestone, m4, 2027-12-31, 0d
    Milestone M5 - TRL 3 Proof-of-Concept Test  :milestone, m5, 2028-06-30, 0d
    Milestone M6 - White Paper, Video & Serahan :milestone, m6, 2028-12-31, 0d
```

### Milestones & KPI Deliverables

| Milestone | Title | Target Period | Deliverables | Grant KPI Link |
| :---: | :--- | :---: | :--- | :--- |
| **M1** | Empirical Instrumentation, Shariah Protocol Formulation, and Ethics Clearance | Month 6 (Q2) | Ethical clearance approval; standardized psychometric assessment instrument; data collection protocol signed off with partner agricultural cooperatives; postgraduate researcher (Master/PhD) successfully enrolled. | Human Capital / Talent Development (1 PhD / 1 Master student enrolled). |
| **M2** | Field Data Collection and Agrarian Credit Scoring Model Calibration | Month 12 (Q4) | Cleaned multi-dimensional dataset (n=450 smallholders); calibrated Agrarian Alternative Credit Scoring (AACS) machine learning pipeline; submission of first Scopus/WoS indexed research manuscript. | Indexed Publications (1 Scopus/WoS journal manuscript submitted). |
| **M3** | Algorithmic Shariah Governance Smart-Contract Protocol Architecture | Month 18 (Q6) | Compiled and formally verified Solidity smart-contract architecture on Hyperledger Besu; decentralized oracle integration layer; formal Shariah compliance audit report. | New Knowledge / Radical Transformation (TRL 2 validated framework). |
| **M4** | Intellectual Property Filing and Integrated System Prototype Assembly | Month 24 (Q8) | Official Intellectual Property (IP) filing submission (Copyright / Utility Innovation on the ASG Micro-Financing Engine); fully integrated decision engine connecting credit scoring with blockchain execution. | Intellectual Property (IP) (1 mandatory IP filing submitted per Lampiran J); Indexed Publications (1 Scopus/WoS journal article published). |
| **M5** | Pilot Cooperative Deployment, Stress Testing, and Impact Evaluation | Month 30 (Q10) | Pilot deployment report across 50 live micro-enterprise transactions; stress-test benchmarking against simulated agricultural shock scenarios; draft Technical Policy White Paper for KUSKOP and KPKM. | New Knowledge / Radical Transformation (TRL 3 proof-of-concept achieved); Indexed Publications (second Scopus/WoS journal manuscript submitted). |
| **M6** | Policy Handover, Final Technical Deliverables, and Serahan Packaging | Month 36 (Q12) | Final Technical Policy White Paper endorsed by ministry/agency stakeholders; 3-minute corporate impact video (English voiceover, mandatory Malay subtitles per Lampiran I); bilingual research infographic poster; project completion report. | Technical Output (endorsed policy white paper); End-of-Project Serahan; Human Capital (PhD thesis submitted / Master graduated). |
