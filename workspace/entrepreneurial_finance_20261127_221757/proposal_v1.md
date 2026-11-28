# Algorithmic Alternative Credit Scoring and Smart-Contract Shariah Micro-Financing Architecture for Underserved Rural Agri-Entrepreneurs

**Grant Scheme:** Geran Penyelidikan Eksploratori dan Transformatif (GET)
**Funding Agency:** Jabatan Pendidikan Tinggi (JPT), Kementerian Pendidikan Tinggi (KPT) Malaysia
**Target Priority / Cluster:** Social Sciences (Business & Finance) / MADANI Big Bold: Empowering MSMEs and Social Enterprises (Anjakan 15) & Agriculture HGHV (Anjakan 13) / MySTIE: Business and Financial Services / Cluster: Social & Economic Wellbeing / Ministry: KUSKOP & KPKM
**Proposed Duration:** 2 or 3 years (24 or 36 months)
**Requested Budget Ceiling:** RM250,000.00

---

## 1. Executive Summary

Smallholder and rural agro-entrepreneurs in Malaysia suffer from systemic credit rationing due to conventional pledgeable collateral deficits, unrecorded cash transactions, and absent formal credit footprints. While financial technology provides emergent mechanisms to evaluate underserved borrowers, existing commercial credit risk algorithms are overwhelmingly calibrated on urban consumer spending, suffering severe predictive degradation when confronted with seasonal, phenologically volatile agricultural production. Concurrently, prevailing Islamic rural microfinance institutions rely on debt-based Murabahah contracts characterized by prohibitive physical asset verification overhead, operational monitoring friction, and rigid default penalties during harvest disruptions. This research advances a radical, transformative (TRL 2 to TRL 3) socio-technical architecture under the Geran Penyelidikan Eksploratori dan Transformatif (GET) scheme. The project formulates a multi-dimensional Agrarian Alternative Credit Scoring (AACS) engine integrating farmer psychometric traits, farm-gate cash-flow proxies, and micro-climate remote sensing telemetry. This predictive engine is coupled with an Algorithmic Shariah Governance (ASG) smart-contract protocol on an enterprise permissioned blockchain (Hyperledger Besu EVM), automating a hybrid Salam-Murabahah micro-equity financing structure equipped with programmatic milestone verification and non-punitive contractual rescheduling rules adhering to Bank Negara Malaysia (BNM) and AAOIFI standards. Over a 36-month timeline with an allocated budget of RM235,000.00, the research conducts empirical sampling across 450 rural smallholders in Kedah, Kelantan, and Terengganu, followed by hardware-in-the-loop pilot deployments with partner agro-financing cooperatives. Key deliverables directly fulfill national KPIs: one mandatory Intellectual Property filing (Copyright and Utility Innovation Patent), two Scopus/WoS indexed journal publications, training of one Master's by research postgraduate talent, and an endorsed Technical Policy White Paper for the Ministry of Entrepreneur and Cooperatives Development (KUSKOP) and Ministry of Agriculture and Food Security (KPKM), directly advancing MADANI Economy Big Bolds 13 and 15.

## 2. Background & Literature Synthesis

Smallholder agricultural credit rationing remains one of the most stubborn structural impediments to rural economic transformation and agrarian productivity across developing economies \cite{thakur2026mapping, lin2019rural, mangsiri2025determinants}. Classical financial intermediation theory highlights that formal commercial banking institutions systematically exclude small-scale agrarian producers because of extreme information asymmetry, elevated administrative transaction costs per dollar lent, and the universal absence of conventional pledgeable fixed collateral \cite{thakur2026mapping, lin2019rural}. In emerging agro-ecosystems, smallholders operate predominantly within undocumented cash networks, lacking formalized financial statements or verifiable credit bureau footprints \cite{lin2019rural, yasen2026informal}. Consequently, producers are frequently driven into informal, high-cost borrowing arrangements that impose onerous repayment burdens during harvest periods and distort crop marketing decisions, substantially eroding net farm income \cite{yasen2026informal}. This liquidity starvation restricts the adoption of high-yield inputs and climate-adaptive farming technologies, dampening overall agricultural productivity and rural income parity \cite{kehinde2026unlocking, rayhan2023role, sobreira2024heterogeneous, shikuku2017smallholder, ojo2024climate}.

To circumvent conventional collateral barriers, academic and industrial interest has pivoted toward alternative data streams and predictive machine learning architectures to evaluate creditworthiness among the financially invisible \cite{njuguna2021poster, olajide2025machine, simumba2018alternative}. Seminal approaches relying on linear discriminant scoring or basic recursive partitioning \cite{novak1999application} have been superseded by supervised ensemble learners capable of ingesting high-dimensional, unstructured non-financial variables—such as mobile telemetry, stakeholder behavioral traits, and psychometric indices \cite{simumba2018alternative, olajide2025machine}. Nevertheless, current deployments face profound domain-transfer limitations. As synthesized by \cite{kumar2026fintech}, contemporary alternative scoring platforms are overwhelmingly engineered for urban consumer micro-loans with frequent, predictable salary-driven liquidity cycles. When deployed in agrarian ecosystems, these models exhibit catastrophic predictive drift because they fail to capture biological crop growth stages, multi-capital farm asset typologies \cite{muriithi2023scalable}, and nuanced farmer innovation adoption dynamics \cite{nyarko2022smallholder, chepkoech2019understanding}.

Concurrently, Islamic microfinance represents an ethical, asset-backed paradigm founded upon risk-sharing and social justice (*Maqasid al-Shariah*) \cite{rahman2007islamic, seibel2006islamic, azmi2020literature, shah2024islamic}. Rural Islamic microfinance institutions (such as Baitul Maal wat Tamwil and agrarian credit cooperatives) predominantly employ debt-based cost-plus (*Murabahah*) sales \cite{fadlun2025accessibility, pramita2024islamic}. Nonetheless, field operations reveal severe vulnerabilities: manual physical asset verification generates unsustainably high administrative overhead, while covariant agricultural risks produce substantial default rates that impair institutional capital adequacy and reputational standing \cite{firdaus2024management, sugihyanto2024reputational, syauqi2023management}. Crucially, when smallholders experience climate shocks or harvest failures, traditional *Murabahah* contracts exhibit severe contractual rigidity; manual debt rescheduling is hindered by complex juristic constraints surrounding late-payment penalties and administrative cost justifications \cite{maulidizen2019implementation, azmi2020literature}.

At the frontier of financial engineering, decentralized ledgers and self-executing smart contracts present a transformative avenue to eliminate verification friction, automate contract enforcement, and ensure real-time auditability \cite{wardani2025implementation, uula2025smart, cahyani2025integration, mabrur2025application}. Distributed ledger frameworks have demonstrated disruptive efficacy in Islamic capital mobilization, including blockchain cash waqf structures \cite{hasanah2026blockchain}, smart Sukuk protocols \cite{muhammad2024presenting, muhammad2025analysing}, and Shariah-compliant equity crowdfunding \cite{abdurrauf2026crowdfunding}. Recent pioneering conceptual work has proposed the paradigm of Algorithmic Shariah Governance (ASG), wherein legal rules, risk-sharing ratios, and juristic covenants are mathematically codified directly into smart contract byte-code \cite{zulkarnaen2025shariah, katterbauer2022innovative}. Despite these conceptual advancements, the literature exhibits a complete void of integrated, field-validated operational systems that synthesize agronomic alternative credit scoring with automated, self-executing Shariah micro-contracts tailored for rural smallholders \cite{kumar2026fintech, wardani2025implementation, hasanah2026blockchain}.

## 3. Problem Statement & Research Gap

Smallholder and rural agro-entrepreneurs in Malaysia face persistent institutional credit rationing and financial exclusion due to conventional collateral deficits, undocumented cash transactions, and absent formal credit footprints \cite{lin2019rural, thakur2026mapping}. Although alternative credit scoring frameworks powered by machine learning offer a viable mechanism to evaluate unbanked borrowers \cite{njuguna2021poster, olajide2025machine, simumba2018alternative}, prevailing credit risk models remain calibrated on urban consumer consumption profiles and static financial histories, suffering severe predictive drift and failure when applied to seasonal, phenologically dependent agricultural production cycles \cite{kumar2026fintech, muriithi2023scalable}. Concurrently, existing Islamic rural microfinance institutions (such as Baitul Maal wat Tamwil and rural credit cooperatives) depend heavily on rigid debt-based Murabahah instruments \cite{fadlun2025accessibility, shah2024islamic}, which suffer from prohibitive physical asset verification costs, operational monitoring overhead, and reputational frictions during crop-failure default events \cite{firdaus2024management, sugihyanto2024reputational, syauqi2023management, maulidizen2019implementation}. Although decentralized ledgers and smart contracts have demonstrated potential for programmatic execution and transaction cost reduction across Islamic capital markets \cite{wardani2025implementation, abdurrauf2026crowdfunding, cahyani2025integration, uula2025smart}, there is an absence of validated, functioning proof-of-concept architectures that interconnect dynamic multi-dimensional agrarian credit scoring (combining psychometrics, farm-gate cash-flow surrogates, and telemetry) with automated Algorithmic Shariah Governance (ASG) protocols for micro-financing \cite{zulkarnaen2025shariah, katterbauer2022innovative, hasanah2026blockchain}. Without an integrated, data-driven credit risk engine linked to self-executing Shariah smart micro-contracts, smallholder agri-producers remain locked out of formal liquidity, severely impeding high-growth high-value agriculture and rural economic resilience.

Three profound research gaps substantiate this inquiry: First, GAP-1 identifies a Seasonally Mismatched and Urban-Biased Alternative Credit Scoring Void \cite{kumar2026fintech, njuguna2021poster, olajide2025machine, thakur2026mapping}, wherein non-traditional models omit psychometric traits \cite{chepkoech2019understanding, nyarko2022smallholder}, localized transaction surrogates \cite{simumba2018alternative}, and crop seasonality \cite{muriithi2023scalable}. Second, GAP-2 highlights Prohibitive Verification Overhead and Contractual Inflexibility in Islamic Agrarian Microfinance \cite{firdaus2024management, sugihyanto2024reputational, maulidizen2019implementation}, wherein existing Murabahah products lack algorithmic restructuring capabilities during climate shocks. Third, GAP-3 reveals the Absence of End-to-End Algorithmic Shariah Governance Smart-Contract Proof-of-Concepts \cite{zulkarnaen2025shariah, wardani2025implementation, hasanah2026blockchain, katterbauer2022innovative}, leaving micro-financing architectures largely theoretical without empirical deployment in rural cooperative testbeds.

## 4. Research Questions, Objectives & Alignment Matrix

To systematically resolve these research gaps and advance technological readiness from TRL 2 (technological concept formulated) to TRL 3 (experimental proof-of-concept validated), this project is structured around three tightly integrated, 1-to-1 matched Research Questions (RQs) and Research Objectives (ROs):

Research Question 1 (RQ1): How can multi-dimensional agrarian data streams—comprising smallholder psychometric profiles, farm-gate cash-flow proxies, and micro-climate telemetry—be formulated into a seasonally synchronized alternative credit scoring algorithm that minimizes default misclassification for collateral-deficient rural agri-entrepreneurs?
Research Objective 1 (RO1): To formulate and calibrate a seasonally synchronized alternative credit scoring model integrating psychometric assessment traits, farm-gate transaction surrogates, and agro-climatic telemetry to predict default risk among rural smallholders.
Proposition 1 (P1): Incorporating non-financial psychometric constructs and agro-climatic telemetry into an ensemble machine learning architecture will yield a statistically significant improvement in credit discrimination (AUC-ROC >= 0.82) compared to baseline linear and urban-calibrated scoring models.

Research Question 2 (RQ2): How can an Algorithmic Shariah Governance (ASG) smart-contract protocol be architected using a hybrid Salam-Murabahah micro-equity structure to eliminate manual verification overhead and automate dynamic, Shariah-compliant contractual rescheduling during harvest disruptions?
Research Objective 2 (RO2): To design and program an Algorithmic Shariah Governance (ASG) smart-contract execution engine executing hybrid Salam-Murabahah micro-financing contracts with programmatic verification and dynamic default-rescheduling logic.
Proposition 2 (P2): Encoding Islamic contractual rules into mathematically verified, oracle-driven smart contracts can eliminate manual on-site asset inspection delays while maintaining absolute Shariah compliance without violating prohibitions on Riba or Gharar.

Research Question 3 (RQ3): What is the technical feasibility, predictive accuracy, and socioeconomic return of value (ROV) of an integrated alternative credit scoring and smart-contract micro-financing proof-of-concept engine when deployed within rural agricultural cooperative environments?
Research Objective 3 (RO3): To empirically validate the integrated alternative credit scoring and smart-contract micro-financing architecture through hardware-in-the-loop pilot simulations and rural cooperative testbeds to evaluate predictive precision, operational cost reductions, and socioeconomic impact.
Proposition 3 (P3): Deploying the unified AACS-ASG proof-of-concept engine will reduce micro-loan origination latency by over 60% and lower administrative monitoring costs by at least 35% across partner agricultural financing cooperatives.

### 4.1 Research Questions
- **RQ1:** How can multi-dimensional agrarian data streams—comprising smallholder psychometric profiles, farm-gate cash-flow proxies, and micro-climate telemetry—be formulated into a seasonally synchronized alternative credit scoring algorithm that minimizes default misclassification for collateral-deficient rural agri-entrepreneurs?
- **RQ2:** How can an Algorithmic Shariah Governance (ASG) smart-contract protocol be architected using a hybrid Salam-Murabahah micro-equity structure to eliminate manual verification overhead and automate dynamic, Shariah-compliant contractual rescheduling during harvest disruptions?
- **RQ3:** What is the technical feasibility, predictive accuracy, and socioeconomic return of value (ROV) of an integrated alternative credit scoring and smart-contract micro-financing proof-of-concept engine when deployed within rural agricultural cooperative environments?

### 4.2 Research Objectives
- **RO1** *(addresses RQ1)*: To formulate and calibrate a seasonally synchronized alternative credit scoring model integrating psychometric assessment traits, farm-gate transaction surrogates, and agro-climatic telemetry to predict default risk among rural smallholders.
- **RO2** *(addresses RQ2)*: To design and program an Algorithmic Shariah Governance (ASG) smart-contract execution engine executing hybrid Salam-Murabahah micro-financing contracts with programmatic verification and dynamic default-rescheduling logic.
- **RO3** *(addresses RQ3)*: To empirically validate the integrated alternative credit scoring and smart-contract micro-financing architecture through hardware-in-the-loop pilot simulations and rural cooperative testbeds to evaluate predictive precision, operational cost reductions, and socioeconomic impact.

### 4.3 RQ–RO–Methodology Alignment Matrix

| RQ | RO | Data Source / Sample | Method & Analysis | Expected Output |
|:---: |:---: |:--- |:--- |:--- |
| **RQ1** | **RO1** | Empirical survey of 450 rural smallholder agri-entrepreneurs across northern and east-coast agricultural corridors of Peninsular Malaysia (Kedah, Kelantan, Terengganu), supplemented by historical cooperative repayment records, farm-gate cash vouchers, and open-source satellite micro-climate telemetry. | Supervised ensemble machine learning (Extreme Gradient Boosting / XGBoost, LightGBM, and Random Forest) paired with recursive feature elimination, psychometric psychographic factor analysis, and synthetic minority oversampling (SMOTE) to handle class imbalance, evaluated via AUC-ROC, F1-score, and Brier score. | A calibrated Agrarian Alternative Credit Scoring (AACS) algorithm and feature importance baseline tailored for collateral-deficient agro-producers, documented in high-impact Scopus/WoS indexed manuscripts. |
| **RQ2** | **RO2** | Formal Shariah compliance parameters and juristic rulings from Bank Negara Malaysia (BNM) Shariah Advisory Council, Islamic cooperative standard operating procedures, and simulated commodity delivery transaction feeds. | Smart-contract domain-specific modeling using Solidity on an enterprise permissioned blockchain testbed (Hyperledger Besu / Ethereum Virtual Machine), incorporating decentralized oracle connectors (Chainlink protocol) and formal verification of contract logic against Algorithmic Shariah Governance (ASG) constraints. | A fully compiled and formally verified Algorithmic Shariah Governance (ASG) smart-contract suite executing automated hybrid Salam-Murabahah financing and dynamic restructuring, submitted for Intellectual Property (IP) copyright/utility innovation filing. |
| **RQ3** | **RO3** | Experimental pilot transaction dataset from 3 partner rural agro-financing cooperatives, involving back-tested historical portfolios (n=1,200 loans) and 50 live micro-enterprise pilot transactions over two agricultural production cycles. | Quasi-experimental field benchmarking, stress testing against simulated covariate climate shocks, transaction throughput (TPS) and gas-cost latency benchmarking, alongside econometric Return of Value (ROV) difference-in-differences impact evaluation. | TRL 3 validated proof-of-concept decision engine, an endorsed Technical Policy White Paper for KUSKOP and KPKM, project corporate impact video, and full postgraduate research completions. |

## 5. Comprehensive Research Methodology

This research adopts a Transformative Design Science Research (DSR) paradigm integrated with rigorous empirical econometrics, structured across three phased Work Packages over 36 months to advance the innovation from TRL 2 to TRL 3.

Phase 1: Empirical Instrumentation and Agrarian Alternative Credit Scoring (RO1, Months 1–12).
A stratified multi-stage purposive sampling strategy will be executed across rural agricultural corridors in Kedah, Kelantan, and Terengganu, targeting 450 smallholder agri-entrepreneurs cultivating paddy, horticulture, and tropical fruits in collaboration with Pertubuhan Peladang Kawasan (PPK) and Federal Agricultural Marketing Authority (FAMA) networks \cite{lin2019rural, thakur2026mapping}. Inclusion criteria require at least two consecutive harvest cycles of cultivation and verified status as unbanked or credit-rationed \cite{mangsiri2025determinants}. Data collection captures three distinct vectors: (a) a validated 80-item psychometric battery measuring entrepreneurial locus of control, financial conscientiousness, and debt repayment morality \cite{chepkoech2019understanding, nyarko2022smallholder}; (b) digitalized farm-gate cash-flow proxies extracted from cooperative fertilizer purchases, seed procurement vouchers, and grain delivery logs \cite{simumba2018alternative, muriithi2023scalable}; and (c) open-source Normalized Difference Vegetation Index (NDVI) and precipitation telemetry via satellite observation APIs to quantify phenological shock exposure \cite{kumar2026fintech, ojo2024climate}.
Data modeling utilizes supervised ensemble machine learning (Extreme Gradient Boosting / XGBoost, LightGBM, and Random Forest), benchmarked against recursive partitioning \cite{novak1999application} and standard logistic regression baselines \cite{olajide2025machine}. To address chronic class imbalance in rural default records, Synthetic Minority Over-sampling Technique (SMOTE) and cost-sensitive loss weighting are applied. Performance is rigorously evaluated using Area Under the Receiver Operating Characteristic (AUC-ROC), Precision-Recall AUC, F1-score, and Brier calibration scores.

Phase 2: Algorithmic Shariah Governance Smart-Contract Protocol (RO2, Months 10–24).
The technical architecture is developed using Solidity on an enterprise permissioned, EVM-compatible distributed ledger (Hyperledger Besu) \cite{wardani2025implementation, hasanah2026blockchain}. The smart contracts codify a hybrid Salam-Murabahah micro-financing mechanism \cite{pramita2024islamic, shah2024islamic}. Under normal seasonal operations, advance disbursements are executed under Bay' al-Salam against verified farming milestones; subsequent commodity liquidation into cooperative aggregators triggers Murabahah proceeds distribution \cite{shah2024islamic, fadlun2025accessibility}. Decentralized oracle connectors (Chainlink protocol) feed external data triggers into the smart contracts \cite{katterbauer2022innovative}. If agro-climatic telemetry signals severe covariate drought or flood events, the smart contract automatically executes non-punitive debt maturity extensions and profit-margin freezes, strictly complying with BNM Shariah Advisory Council standards and eliminating penalty friction \cite{maulidizen2019implementation, zulkarnaen2025shariah, abdurrauf2026crowdfunding}. Formal mathematical verification is conducted using Slither and Mythril security suites to eliminate gas anomalies, re-entrancy vulnerabilities, and logical flaws.

Phase 3: Integration, Cooperative Pilot Testbed, and Impact Econometrics (RO3, Months 22–36).
The scoring engine and ASG smart contracts are integrated into a unified decision dashboard via secure RESTful APIs. Pilot deployment is executed in partnership with three rural agro-financing cooperatives, utilizing historical back-testing across 1,200 closed micro-loans and a prospective hardware-in-the-loop pilot across 50 live micro-enterprise transactions over two cropping seasons. Technical benchmarking assesses transactions-per-second (TPS), oracle latency, and gas execution expenditures. Socioeconomic Return of Value (ROV) and operational efficiency are quantified via quasi-experimental Difference-in-Differences (DiD) econometric modeling, measuring reductions in underwriting processing time, loan servicing overhead, and default provisions compared to conventional manual Murabahah financing \cite{firdaus2024management, sugihyanto2024reputational, syauqi2023management}.

Ethics, Data Governance, and Risk Management:
Institutional ethics approval will be obtained from the University Human Research Ethics Committee prior to field data collection. Informed consent forms administered in Bahasa Malaysia guarantee anonymity and voluntary participation. Data management strictly adheres to the Malaysian Personal Data Protection Act 2010 (PDPA). All on-chain records store cryptographic SHA-256 hashes of transactions to ensure total privacy of individual yields and revenues, while off-chain data repositories are encrypted via AES-256. Risk governance incorporates dual-oracle verification to prevent false telemetry triggers, continuous oversight by a senior Islamic banking mentor to guarantee strict Shariah integrity, and localized Bahasa Malaysia user interfaces to overcome rural technological barriers.

### 5.1 Research Architecture & Operational Flowchart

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

## 6. Project Schedule, Gantt Chart & Milestones

The project is governed across 36 months through four structured Work Packages (WPs), supervised by a multi-disciplinary research team comprising the Principal Investigator (Fintech/Finance), Co-Investigator 1 (Computer Science/AI), Co-Investigator 2 (Islamic Banking/Shariah Law), and an appointed Senior Academic Mentor holding Gred Khas C / Full Professor status in Islamic Finance:

- Work Package 1: Empirical Credit Scoring & Instrumentation (Months 1–12): Development and pre-testing of the 80-item psychometric tool, ethics clearance submission, FAMA/PPK cooperative liaison, field data collection across 450 rural smallholders in Kedah, Kelantan, and Terengganu, and calibration of the ensemble machine learning scoring engine.
- Work Package 2: Algorithmic Shariah Governance & Smart-Contract Engineering (Months 10–24): Architectural formalization of the hybrid Salam-Murabahah contract state machine, Solidity programming on Hyperledger Besu, oracle middleware integration, and Slither/Mythril security audits.
- Work Package 3: System Integration, Testbed Pilot & Stress Testing (Months 22–36): API middleware linking scoring outputs to smart contract issuance, testbed deployment across 50 live cooperative pilot transactions, econometric difference-in-differences impact evaluation, and technical stress-testing against simulated climate shocks.
- Work Package 4: Governance, Intellectual Property & Serahan Deliverables (Months 1–36): Bi-annual progress reporting (Form P-R and K-RMC), mandatory Intellectual Property filing by Month 24, drafting of two Scopus/WoS indexed manuscripts, completion and defense of the Master's by research thesis, production of the 3-minute corporate impact video (English voiceover with mandatory Bahasa Melayu subtitles per Lampiran I), and delivery of the endorsed Technical Policy White Paper to KUSKOP and KPKM.

Project Milestones:
- Milestone M1 (Month 6): Ethics clearance obtained; survey instrumentation validated; 1 full-time Master's GRA enrolled.
- Milestone M2 (Month 12): Cleaned dataset of 450 respondents assembled; AACS ML model calibrated; first Scopus journal manuscript submitted.
- Milestone M3 (Month 18): Smart-contract ASG state machine compiled and audited; TRL 2 technological concept validated.
- Milestone M4 (Month 24): Mandatory Intellectual Property (IP) filing lodged (Copyright / Utility Innovation on the ASG engine); first Scopus article published.
- Milestone M5 (Month 30): Cooperative pilot completed across 50 transactions; second Scopus manuscript submitted; draft white paper compiled.
- Milestone M6 (Month 36): TRL 3 proof-of-concept achieved; final white paper formally endorsed by KUSKOP/KPKM; 3-minute bilingual video and serahan infographics delivered; Master's thesis passed.

### 6.1 Implementation Timeline (Gantt Chart)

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

### 6.2 Key Project Milestones & Deliverables

| Milestone | Title | Target Period | Deliverables | KPI Contribution |
|:---: |:--- |:---: |:--- |:--- |
| **M1** | Empirical Instrumentation, Shariah Protocol Formulation, and Ethics Clearance | Month 6 (Q2) | Ethical clearance approval; standardized psychometric assessment instrument; data collection protocol signed off with partner agricultural cooperatives; postgraduate researcher (Master/PhD) successfully enrolled. | Human Capital / Talent Development (1 PhD / 1 Master student enrolled). |
| **M2** | Field Data Collection and Agrarian Credit Scoring Model Calibration | Month 12 (Q4) | Cleaned multi-dimensional dataset (n=450 smallholders); calibrated Agrarian Alternative Credit Scoring (AACS) machine learning pipeline; submission of first Scopus/WoS indexed research manuscript. | Indexed Publications (1 Scopus/WoS journal manuscript submitted). |
| **M3** | Algorithmic Shariah Governance Smart-Contract Protocol Architecture | Month 18 (Q6) | Compiled and formally verified Solidity smart-contract architecture on Hyperledger Besu; decentralized oracle integration layer; formal Shariah compliance audit report. | New Knowledge / Radical Transformation (TRL 2 validated framework). |
| **M4** | Intellectual Property Filing and Integrated System Prototype Assembly | Month 24 (Q8) | Official Intellectual Property (IP) filing submission (Copyright / Utility Innovation on the ASG Micro-Financing Engine); fully integrated decision engine connecting credit scoring with blockchain execution. | Intellectual Property (IP) (1 mandatory IP filing submitted per Lampiran J); Indexed Publications (1 Scopus/WoS journal article published). |
| **M5** | Pilot Cooperative Deployment, Stress Testing, and Impact Evaluation | Month 30 (Q10) | Pilot deployment report across 50 live micro-enterprise transactions; stress-test benchmarking against simulated agricultural shock scenarios; draft Technical Policy White Paper for KUSKOP and KPKM. | New Knowledge / Radical Transformation (TRL 3 proof-of-concept achieved); Indexed Publications (second Scopus/WoS journal manuscript submitted). |
| **M6** | Policy Handover, Final Technical Deliverables, and Serahan Packaging | Month 36 (Q12) | Final Technical Policy White Paper endorsed by ministry/agency stakeholders; 3-minute corporate impact video (English voiceover, mandatory Malay subtitles per Lampiran I); bilingual research infographic poster; project completion report. | Technical Output (endorsed policy white paper); End-of-Project Serahan; Human Capital (PhD thesis submitted / Master graduated). |

## 7. Expected Outcomes, KPIs & National/Academic Impact

The expected outcomes and Return of Value (ROV) strictly fulfill and exceed the mandatory KPIs outlined in the GET grant guidelines:

1. Intellectual Property (IP): Submission of one (1) mandatory official Intellectual Property filing per Lampiran J, targeted as a Utility Innovation Patent / Copyright on the 'Algorithmic Shariah Governance Smart-Contract Decision Engine for Agrarian Micro-Financing' by Month 24.
2. Indexed High-Impact Publications: A minimum of two (2) research articles published in high-impact Scopus/WoS indexed journals (e.g., Technological Forecasting and Social Change, Journal of Islamic Accounting and Business Research, or IEEE Access), fully acknowledging JPT KPT GET funding and the project grant code.
3. Human Capital & Talent Development: Production and graduation of one (1) full-time Malaysian Master of Science (by research) postgraduate student, trained at the intersection of financial technology, data science, and Islamic commercial jurisprudence, enhancing future-ready national talent.
4. Technical Policy Output: Delivery and formal written endorsement of an actionable Technical Policy White Paper titled 'Algorithmic Shariah Micro-Financing: Regulatory Sandbox and Operational Guidelines for Agrarian Cooperatives', presented to the Ministry of Entrepreneur and Cooperatives Development (KUSKOP), Ministry of Agriculture and Food Security (KPKM), and Bank Negara Malaysia (BNM).
5. New Knowledge and Technological Transformation: Radical structural transformation of rural credit delivery from subjective, collateral-bound procedures to an automated, seasonally synchronized TRL 3 proof-of-concept decision engine, slashing operational verification costs by at least 35% and accelerating micro-credit disbursements from weeks to hours.
6. End-of-Project Serahan Deliverables: Production of a professional 3-minute corporate impact video (featuring high-definition graphics, English narration, and mandatory Bahasa Melayu subtitles per Lampiran I), bilingual research infographics, and a comprehensive final project report submitted within 6 months of financial close.

## 8. Budget Justification Summary

The requested funding allocation of RM235,000.00 across 36 months strictly adheres to the GET ceiling (RM250,000.00) and complies with all allowable and non-allowable item rules:

- Vot 11000 (GRA Allowances - RM90,000.00 | 38.3%): Monthly allowance for one (1) full-time Malaysian Master's by research Graduate Research Assistant (GRA) at the approved GET rate of RM2,500.00/month for 36 months (RM2,500 x 36 = RM90,000.00). The GRA serves as the primary researcher executing field sampling, ML feature calibration, and blockchain node testbed maintenance.
- Vot 21000 (Travel & Transportation - RM34,000.00 | 14.5% <= 20% cap): Domestic travel for primary fieldwork across Kedah, Kelantan, and Terengganu (mileage, toll, and subsistence allowances for field enumerations across 450 smallholders over three harvest cycles = RM22,000.00); domestic travel for presentation at one premier national fintech conference = RM4,000.00; and attendance by PI at an approved high-impact ASEAN/international fintech conference in Year 3 to disseminate findings = RM8,000.00 (within the strict 20% threshold).
- Vot 24000 (Rentals - RM12,000.00 | 5.1%): Rental of temporary high-performance GPU cloud computing instances (AWS/Google Cloud EC2) for training compute-heavy ensemble models and hosting the distributed Hyperledger Besu testnet nodes during pilot phases (accompanied by formal vendor quotations).
- Vot 27000 (Research Supplies & Materials - RM11,000.00 | 4.7%): Consumable field survey supplies, secure tokens, API data connectors for satellite weather/precipitation repositories, and survey documentation packages for cooperative respondents.
- Vot 28000 (Maintenance & Minor Repair - RM5,000.00 | 2.1%): Maintenance and software calibration of existing institutional research laboratory workstation servers hosting the cooperative data ingestion pipeline.
- Vot 29000 (Professional Services & Publications - RM43,000.00 | 18.3%): Article Processing Charges (APC) for two (2) Scopus/WoS indexed open-access journal publications (RM16,000.00); honorarium for 450 rural smallholder survey respondents and cooperative enumerators (RM30/subject = RM13,500.00); honorarium for two external expert Shariah/Fintech validators (RM3,500.00); professional language editing, proofreading, and translation services (RM4,000.00); and professional production of the mandatory 3-minute corporate impact video with Malay subtitles and bilingual infographic serahan (RM6,000.00).
- Vot 35000 (Specialized Accessories & Equipment - RM40,000.00 | 17.0% <= 30% cap): Procurement of one dedicated enterprise-grade blockchain testbed server node with hardware cryptographic security module (HSM) for local simulation of permissioned smart contracts and hardware-in-the-loop pilot testing with partner cooperatives (accompanied by three formal supplier quotations; strictly excluding general office ICT equipment).

Total Proposed Budget: RM235,000.00 (Directly within the RM250,000.00 maximum ceiling).

## 9. Verified References Cited (`references.bib`)

- `[thakur2026mapping]` (2026) — Mapping Barriers and Enablers to Institutional Lending for Smallholder Farmers: An Integrative Review and Research Agenda
- `[lin2019rural]` (2019) — Rural Credit Constraint and Informal Rural Credit Accessibility in China
- `[mangsiri2025determinants]` (2025) — Determinants of Financial Access for Smallholder Farmers in Thailand: Challenges, Credit Assessment Criteria, Credit Literacy, and Loan Access
- `[yasen2026informal]` (2026) — Informal Debt and Agricultural Marketing Decisions of Smallholder Farmers
- `[kehinde2026unlocking]` (2026) — Unlocking yield potential through credit access: insights from smallholder tomato farmers in Nigeria
- `[rayhan2023role]` (2023) — The Role of Rural Credit in Agricultural Technology Adoption: The Case of Boro Rice Farming in Bangladesh
- `[sobreira2024heterogeneous]` (2024) — Heterogeneous regional effects of rural credit on agricultural production in Brazil
- `[shikuku2017smallholder]` (2017) — Smallholder farmers’ attitudes and determinants of adaptation to climate risks in East Africa
- `[ojo2024climate]` (2024) — Climate change vulnerability and adaptive capacity of smallholder farmers: A financing gap perspective
- `[njuguna2021poster]` (2021) — Poster: A Scoping Review of Alternative Credit Scoring Literature
- `[olajide2025machine]` (2025) — Machine learning for financial inclusion in agriculture: A study of AI-based credit scoring tools in rural Nigeria
- `[simumba2018alternative]` (2018) — Alternative Scoring Factors using Non-Financial Data for Credit Decisions in Agricultural Microfinance
- `[novak1999application]` (1999) — Application of Recursive Partitioning to Agricultural Credit Scoring
- `[kumar2026fintech]` (2026) — FinTech for Smallholder Agriculture: Digital Credit, Alternative Data and the Future of Rural Finance
- `[muriithi2023scalable]` (2023) — A scalable approach to improve CSA targeting practices among smallholder farmers
- `[nyarko2022smallholder]` (2022) — Do smallholder farmers belong to the same adopter category? An assessment of smallholder farmers innovation adopter categories in Ghana
- `[chepkoech2019understanding]` (2019) — Understanding adaptive capacity of smallholder African indigenous vegetable farmers to climate change in Kenya
- `[rahman2007islamic]` (2007) — Islamic Microfinance: A Missing Component in Islamic Banking
- `[seibel2006islamic]` (2006) — Islamic Microfinance in Indonesia
- `[azmi2020literature]` (2020) — Literature Survey on Islamic Microfinance
- `[shah2024islamic]` (2024) — Islamic Banking and Microfinance Product Mechanism
- `[fadlun2025accessibility]` (2025) — Accessibility of Murabahah Financing for Coastal Fishermen (Systemic Approach in the Perspective of Maqashid al-Sharia)
- `[pramita2024islamic]` (2024) — ISLAMIC ECONOMIC LAW ON MUSYARAKAH AND MURABAHAH: IMPACTS ON ISLAMIC BANKING GROWTH
- `[firdaus2024management]` (2024) — Management Risks In Financing Murabahah At BMT PT. South Kalimantan Regional Development Bank
- `[sugihyanto2024reputational]` (2024) — REPUTATIONAL, CREDIT, OPERATIONAL RISK TO MURABAHAH MARGIN INCOME. QUALITY OF PROFIT: CAR, ROE
- `[syauqi2023management]` (2023) — MANAGEMENT OF MURABAHAH FINANCING STRATEGY IN BMT NU SINGGAHAN TUBAN
- `[maulidizen2019implementation]` (2019) — THE IMPLEMENTATION OF RESCHEDULING IN MURĀBAḤAH MICRO FINANCING AT BANK SYARIAH MANDIRI INDONESIA
- `[wardani2025implementation]` (2025) — Implementation of Blockchain-Based Smart Contracts in Islamic Finance: Opportunities and Challenges
- `[uula2025smart]` (2025) — Smart Contracts and the Islamic Finance Industry
- `[cahyani2025integration]` (2025) — Integration of Blockchain-Based Smart Contracts as a Solution for Automation and Sharia Compliance in Islamic Banking Products
- `[mabrur2025application]` (2025) — THE APPLICATION OF BLOCKCHAIN TECHNOLOGY AND SMART CONTRACTS IN SHARIA FINTECH: OPPORTUNITIES AND CHALLENGES
- `[hasanah2026blockchain]` (2026) — A Blockchain-Based Cash Waqf Model for Financing Ultra-Micro Enterprises in Indonesia
- `[muhammad2024presenting]` (2024) — Presenting a Smart Sukuk Model for Islamic Microfinance Institutions in Bangladesh: Towards Achieving SDGs
- `[muhammad2025analysing]` (2025) — Analysing the opportunities of using a smart Sukuk model for Islamic microfinance institutions in Bangladesh
- `[abdurrauf2026crowdfunding]` (2026) — Crowdfunding, Blockchain, and Smart Contracts in Islamic Finance: Evaluating Compliance with Maqasid al-Shariah
- `[zulkarnaen2025shariah]` (2025) — Shariah in the Age of Blockchain: Rethinking Legal Authority and Smart Contracts in Decentralized Islamic Finance
- `[katterbauer2022innovative]` (2022) — An Innovative AI Blockchain Framework for Islamic Microfinancing
