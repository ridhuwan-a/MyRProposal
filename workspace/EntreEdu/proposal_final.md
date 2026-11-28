# A Multi-Dimensional Longitudinal Impact Assessment Framework for Higher Education Entrepreneurship Ecosystems: Evaluating Competency Formation and Venture Viability

**Grant Scheme:** Skim Dana Kecemerlangan Penyelidikan Strategik Universiti (Mission-Based Grant)
**Funding Agency:** Pusat Pengurusan Penyelidikan (RMC), Pejabat Timbalan Naib Canselor (Penyelidikan & Inovasi), Universiti Malaysia Kelantan (UMK)
**Target Priority / Cluster:** Geran Penyelidikan Strategik / Geran Penyelidikan Konsortium; UMK Thrust: Keusahawanan, Kreativiti dan Warisan & Dasar, Sosial dan Komuniti; KPT Area: Sains Sosial
**Proposed Duration:** 12 months (maximum 1 extension of up to 6 months permitted without additional funding).
**Requested Budget Ceiling:** RM100,000.00 (under Geran Penyelidikan Strategik / Geran Penyelidikan Konsortium category ceiling of RM100,000.00).
**Research Paradigm:** `pragmatism`
**Theoretical Lens:** Synthesized Human Capital Theory and Experiential Learning Theory

---

## 1. Executive Summary

Higher education institutions invest substantial financial and pedagogical capital into entrepreneurship education and campus incubation ecosystems. However, institutional decision-making remains constrained by static cross-sectional evaluations of subjective intentions, operational decoupling between experiential curricula and business incubators, and the absence of recursive digital governance feedback loops. National data from the Ministry of Higher Education (KPT) Graduate Tracer Study (Sistem Kajian Pengesanan Graduan, SKPG) reveals that while over 85% of Malaysian public university undergraduates complete mandatory entrepreneurship coursework, only 11.2% pursue business venture formation upon graduation. At Universiti Malaysia Kelantan (UMK), institutional analytics from the Centre for Entrepreneurship Education and Development (CEED) indicate that across more than 2,800 students completing core experiential entrepreneurship modules annually across the Bachok, Kota, and Jeli campuses, fewer than 9.5% transition into formal enterprise registration (Companies Commission of Malaysia / SSM) and less than 4.0% enter the campus incubator pipeline. This 12-month program, submitted under the UMK Mission-Based Grant scheme (Geran Penyelidikan Strategik / Konsortium, RM100,000 budget envelope), formulates an integrated, multi-level evaluation framework grounded in synthesized Human Capital Theory and Experiential Learning Theory. Adopting an explanatory sequential mixed-methods design (QUAN -> qual) across four faculties (FKP, FTKW, FIAT, and FHP), Project 1 tracks a cohort of 450 undergraduate students over two longitudinal waves (T0 baseline and T1 post-intervention) linked directly to 120 incubator pipeline applicants. Quantitative analysis utilizes Repeated-Measures MANOVA, Propensity Score Matching (PSM), Heckman two-step selection correction, and Covariance-Based Structural Equation Modeling (CB-SEM) with 5,000 bootstrap resamples to assess the formation of cognitive, non-cognitive, and behavioral competencies and evaluate their mediating role in venture gestation milestones. Project 2 conducts 20 purposive key informant interviews and a two-round Delphi panel to design, validate, and deploy a functional digital impact assessment dashboard (Streamlit/Docker) and an institutional policy white paper for university management and KPT. Deliverables fully comply with strategic grant KPIs, including two Q1/Q2 Web of Science/Scopus journal manuscripts, one joint national external research grant proposal (FRGS), an operational software prototype, and structured governance featuring a designated Next Appointed Leader (NAL).

## 2. Background, Literature Synthesis & Theoretical Framework

Evaluating the efficacy of higher education entrepreneurship ecosystems demands robust theoretical grounding in how human capital accumulates through structured experiential interventions \cite{unger2006entrepreneurial, tosta2026entrepreneurial}. Early conceptual models demonstrated that investments in task-related knowledge and cognitive skills exert stronger effects on entrepreneurial survival than generic educational attainment \cite{unger2006entrepreneurial}. When extended into university settings, experiential learning functions as a primary transmission mechanism, transforming action-based reflection into operational capabilities \cite{anwar2021inspiring, kusumawijaya2024sustaining, kamaruzaman2026entrepreneurial}. Contemporary pedagogical frameworks underscore a spectrum of experiential methodologies, ranging from design thinking and gamified simulations \cite{clarke2025simulating, grivokostopoulou2019examining, baltador2024design} to venture-creation and value-creation learning modes \cite{lackeus2020comparing, kozlinska2020entrepreneurial}. These action-oriented learning modes develop multi-dimensional competency clusters, encompassing cognitive abilities such as business modeling and financial literacy, as well as non-cognitive traits like ambiguity tolerance, self-efficacy, and grit \cite{arruti2020international, voda2019impact, koape2024effect, razzak2026unlocking}.

Parallel to academic curricular programs, university business incubators (UBIs) and accelerator infrastructures provide critical incubation services, physical facilities, mentorship, and commercialization pathways necessary for student-led enterprise survival \cite{karatasozkan2005university, hausberg2018business, asghar2022scientometric}. Campus incubators furnish specialized social and organizational capital that buffers nascent ventures against high initial failure rates \cite{isabelle2013factors, bone2019impact, leitao2022business}. Nevertheless, empirical research highlights that incubation efficacy depends fundamentally on mentor capability, institutional embeddedness, and alignment with academic pipelines \cite{mattushek2022entrepreneurial, guerrero2021role, galbraith2022guest}. In most university contexts, academic classrooms and campus business incubators operate within separate administrative units, rarely sharing systematic tracking frameworks to examine whether experiential competencies acquired during coursework persist and translate into tangible venture gestation milestones \cite{wiradinata2019role, asghar2022scientometric, shehhi2026effect}.

Compounding this structural disconnect is an institutional governance deficit across higher education institutions \cite{kamovich2017search, chhabra2021entrepreneurship}. Extensive systematic reviews demonstrate that the vast majority of impact studies remain confined to immediate post-course student satisfaction or static intention surveys derived from the Theory of Planned Behaviour \cite{fayolle2006assessing, rauch2014putting, nabi2016impact, huangsaad2018entrepreneurship}. Cross-sectional intention metrics fail to reflect durable competency acquisition or actual venture emergence over time \cite{ndofirepi2017entrepreneurship, nabi2011graduate}. Furthermore, national entrepreneurship education policies frequently propagate centralized strategic mandates without operationalizing localized digital monitoring tools or recursive feedback loops \cite{singh2026education, cihan2026policy, rahmawati2026role}. Within emerging higher education environments, including Malaysian public universities, the lack of standardized assessment dashboards impedes institutional leaders and ministerial stakeholders from empirically diagnosing curricular pipeline performance, targeting intervention resources, and maximizing student venture commercialization \cite{mohammad2022social, ao2021south, omoankhanlen2010framework, nair2018handbook}.

### 2.1 Conceptual Framework (Synthesized Human Capital Theory and Experiential Learning Theory)

Human Capital Theory \cite{unger2006entrepreneurial, tosta2026entrepreneurial} posits that investments in knowledge, skills, and cognitive capabilities enhance economic productivity and venture performance, but classical proxies fail to explain nascent startup gestation. Integrating Experiential Learning Theory \cite{kozlinska2020entrepreneurial, lackeus2020comparing} resolves this limitation by conceptualizing the transformation of concrete action-based learning cycles into multi-dimensional human capital assets (cognitive, non-cognitive, and behavioral competencies). This synthesized lens explains how university experiential modules foster competencies that survive transition barriers into campus business incubators and drive nascent venture viability \cite{koape2024effect, shehhi2026effect, leitao2022business}.

![Theoretical & Conceptual Framework](figures/conceptual_framework.png)

| Construct / Dimension | Role | Operational Definition / Indicator |
|:--- |:---: |:--- |
| **Experiential Entrepreneurship Pedagogy** | `IV` | Exposure to action-based venture creation, business simulations, and client consulting measured via an adapted 6-item scale \cite{lackeus2020comparing, kozlinska2020entrepreneurial}. |
| **Cognitive Entrepreneurial Competencies** | `Mediator` | Acquisition of opportunity recognition capability, business model formulation, and venture budgeting literacy measured through validated 5-point Likert scales \cite{unger2006entrepreneurial, kozlinska2020entrepreneurial}. |
| **Non-Cognitive Entrepreneurial Competencies** | `Mediator` | Psychological assets including entrepreneurial self-efficacy, ambiguity tolerance, and perseverance/grit measured via established inventories \cite{baltador2024design, voda2019impact}. |
| **Incubator Infrastructure & Mentorship Support** | `Moderator` | Perceived accessibility and quality of campus incubator facilities, maker spaces, coaching, and peer networking \cite{hausberg2018business, bone2019impact, mattushek2022entrepreneurial}. |
| **Nascent Venture Gestation Milestones** | `DV` | Objective composite gestational milestone score (0-10 index) capturing progressive behavioral stages: customer discovery logs, prototype iteration, supplier agreements, SSM registration, revenue generation, and incubator entry \cite{shehhi2026effect}. |
| **Prior Entrepreneurial Exposure & Family Business Background** | `Control` | Dichotomous and categorical controls measuring previous self-employment history and family business ownership \cite{ndofirepi2017entrepreneurship, voda2019impact}. |

#### Hypotheses / Propositions
- H1: Participation in experiential entrepreneurship education positively and significantly enhances students' cognitive and non-cognitive entrepreneurial competencies longitudinally from T0 to T1.
- H2: Cognitive and non-cognitive entrepreneurial competencies positively mediate the relationship between experiential entrepreneurship pedagogy and nascent venture gestation behaviors.
- H3: University incubator infrastructure and mentorship support positively moderate the relationship between acquired entrepreneurial competencies and nascent venture gestation milestones.
- P1: Establishing a recursive digital dashboard feedback loop directly bridges curricular competency assessment and incubator pipeline conversion in higher education governance.

## 3. Problem Statement & Research Gap

Higher education institutions allocate substantial budgets to entrepreneurship courses and campus incubation spaces, yet systematic evaluation is hindered by three structural deficits. Nationally, the Ministry of Higher Education (KPT) Graduate Tracer Study (SKPG) indicates that despite pervasive enterprise curriculum rollouts across public universities, graduate venture founding rates plateau at approximately 11.2%, failing to meet the entrepreneurial targets outlined in the National Entrepreneurship Policy 2030 (DKN 2030). Locally at Universiti Malaysia Kelantan (UMK), institutional records from the Centre for Entrepreneurship Education and Development (CEED) reveal an acute conversion drop-off: out of more than 2,800 students completing compulsory university-wide experiential entrepreneurship courses each academic year across the Faculty of Entrepreneurship and Business (FKP), Faculty of Creative Technology and Heritage (FTKW), Faculty of Agro-Based Industry (FIAT), and Faculty of Hospitality, Tourism and Wellness (FHP), only 268 student enterprises (9.5%) attain formal SSM business registration, and fewer than 110 enterprises (3.9%) successfully transition into the CEED business incubation pipeline. These baseline figures demonstrate three fundamental research and policy gaps:

First, systematic reviews show that over 80% of empirical impact assessments rely on static, cross-sectional pre- and post-test designs that measure subjective entrepreneurial intentions rather than objective venture gestation milestones and durable competency retention \cite{nabi2016impact, huangsaad2018entrepreneurship, fayolle2006assessing}. Grounding evaluations predominantly in the Theory of Planned Behaviour captures short-term cognitive attitudes while obscuring the critical behavioral transition from intent to nascent venture execution \cite{rauch2014putting, shehhi2026effect, koape2024effect}.

Second, an empirical and operational decoupling persists between experiential classroom curricula and campus business incubators. While action-based experiential pedagogies build foundational human capital \cite{lackeus2020comparing, kozlinska2020entrepreneurial, kamaruzaman2026entrepreneurial}, university incubators frequently function as isolated units without systematic tracking mechanisms to verify whether curricular competency gains transfer into venture survival within the incubator pipeline \cite{wiradinata2019role, asghar2022scientometric, leitao2022business, mattushek2022entrepreneurial}.

Third, higher education governance frameworks lack constructive alignment among pedagogical learning outcomes, incubation metrics, and institutional decision-making \cite{kamovich2017search, chhabra2021entrepreneurship}. Top-down policy directives operate without recursive empirical feedback loops, leaving university leadership and national policymakers without standardized digital benchmarking dashboards to optimize resource allocation and support student enterprises \cite{rahmawati2026role, cihan2026policy, mohammad2022social, singh2026education}.

This project directly addresses these gaps: (1) GAP-1 by replacing static intention surveys with a two-wave longitudinal panel study measuring cognitive, non-cognitive, and behavioral gestation indicators across diverse undergraduate cohorts \cite{nabi2016impact, shehhi2026effect}; (2) GAP-2 by modeling the structural pathways and contextual moderation linking experiential coursework to campus incubator conversion \cite{wiradinata2019role, leitao2022business}; and (3) GAP-3 by formulating a validated digital assessment dashboard and policy white paper for university governance \cite{kamovich2017search, rahmawati2026role}.

## 4. Research Questions, Objectives & Alignment Matrix

To resolve the identified empirical and structural gaps, this research program establishes three interrelated Research Questions (RQs) mapped one-to-one to targeted Research Objectives (ROs):

RQ1: How do multi-dimensional entrepreneurial competencies (cognitive, non-cognitive, and behavioral) develop longitudinally among undergraduate students participating in experiential entrepreneurship curricula across academic faculties?
RO1: To evaluate the longitudinal trajectory and retention of multi-dimensional entrepreneurial competencies (cognitive, non-cognitive, and behavioral) across multi-faculty undergraduate student cohorts.

RQ2: To what extent do acquired entrepreneurial competencies mediate the relationship between experiential curricular interventions and nascent venture gestation behaviors within university incubator pipelines?
RO2: To empirically model the structural mediating mechanisms linking experiential curricular exposure to nascent venture gestation behaviors and incubator conversion.

RQ3: How can institutional governance mechanisms, curriculum-incubator pipeline synergies, and longitudinal performance indicators be synthesized into an operational digital assessment dashboard for higher education management?
RO3: To formulate and validate an institutional impact assessment framework and digital benchmarking dashboard to guide university governance and strategic policy refinement.

These objectives test three structural hypotheses and one governance proposition: H1 posits that participation in experiential entrepreneurship education positively enhances students' cognitive and non-cognitive entrepreneurial competencies longitudinally from T0 to T1 \cite{kozlinska2020entrepreneurial, koape2024effect}. H2 posits that cognitive and non-cognitive competencies mediate the effect of experiential pedagogy on nascent venture gestation behaviors \cite{shehhi2026effect}. H3 posits that university incubator infrastructure and mentorship support moderate the relationship between acquired competencies and venture gestation milestones \cite{bone2019impact, leitao2022business}. Finally, Proposition 1 posits that establishing a recursive digital dashboard feedback loop directly bridges curricular competency evaluation and incubator pipeline conversion in higher education governance \cite{kamovich2017search, rahmawati2026role}.

### 4.1 Research Questions
- **RQ1:** How do multi-dimensional entrepreneurial competencies (cognitive, non-cognitive, and behavioral) develop longitudinally among undergraduate students participating in experiential entrepreneurship curricula across academic faculties?
- **RQ2:** To what extent do acquired entrepreneurial competencies mediate the relationship between experiential curricular interventions and nascent venture gestation behaviors within university incubator pipelines?
- **RQ3:** How can institutional governance mechanisms, curriculum-incubator pipeline synergies, and longitudinal performance indicators be synthesized into an operational digital assessment dashboard for higher education management?

### 4.2 Research Objectives
- **RO1** *(addresses RQ1)*: To evaluate the longitudinal trajectory and retention of multi-dimensional entrepreneurial competencies (cognitive, non-cognitive, and behavioral) across multi-faculty undergraduate student cohorts.
- **RO2** *(addresses RQ2)*: To empirically model the structural mediating mechanisms linking experiential curricular exposure to nascent venture gestation behaviors and incubator conversion.
- **RO3** *(addresses RQ3)*: To formulate and validate an institutional impact assessment framework and digital benchmarking dashboard to guide university governance and strategic policy refinement.

### 4.3 RQ–RO–Methodology Alignment Matrix

| RQ | RO | Data Source / Sample | Method & Analysis | Expected Output |
|:---: |:---: |:--- |:--- |:--- |
| **RQ1** | **RO1** | Two-wave longitudinal cohort survey (T0 baseline at semester start, T1 exit at semester completion; N=450 undergraduate students across UMK entrepreneurship courses in FKP, FTKW, FIAT, and FHP). | Repeated-measures multivariate analysis of variance (RM-MANOVA) and latent growth modeling to assess longitudinal shifts across cognitive, non-cognitive, and behavioral competency domains. | Empirical baseline profile, growth trajectory parameters, and comparative disciplinary competency retention benchmarks across undergraduate cohorts. |
| **RQ2** | **RO2** | Paired longitudinal student dataset matched with UMK campus incubator tracking records and nascent venture registry (N=450 students, including N=120 incubator pipeline applicants). | Covariance-based Structural Equation Modeling (CB-SEM) with bootstrapping (5,000 resamples), multi-group invariance testing across faculties, PSM/Heckman endogeneity corrections, and hurdle/zero-inflated milestone modeling. | A validated structural econometric model delineating the transition mechanisms from experiential human capital acquisition to nascent venture gestation milestones. |
| **RQ3** | **RO3** | Purposive semi-structured qualitative interviews with university leadership, incubator managers, and student entrepreneurs (N=20), triangulated with institutional KPI records. | Thematic framework analysis coupled with a two-round Delphi consensus panel to establish indicator weighting and prototype a multi-criteria digital decision-support dashboard. | A functional digital impact assessment dashboard prototype, an institutional intervention blueprint, and a policy white paper submitted to university leadership and KPT. |

## 5. Comprehensive Research Methodology

**Philosophical Positioning (`pragmatism`):** Relational and pluralist ontology acknowledging both an objective, measurable empirical reality (competency scores, venture registration milestones, incubation pipeline throughput) and socially constructed, context-dependent institutional realities (pedagogical perceptions, administrative friction, incubator mentoring cultures). Pragmatic warranted assertibility evaluates valid knowledge by practical consequences and actionable utility in resolving organizational challenges. It integrates quantitative structural explanation with qualitative interpretive contextualization to bridge educational theory and institutional governance. An Explanatory Sequential Mixed-Methods design (QUAN -> qual) is deployed across 12 months. Strand 1 (Quantitative, priority weighting 60%) executes a 2-wave longitudinal cohort survey (N=450) and CB-SEM mediation analysis, enforcing statistical power (>0.90), multi-group measurement invariance across faculty cohorts, and endogeneity diagnostic controls. Strand 2 (Qualitative, priority weighting 40%) executes 20 semi-structured interviews and a 2-round Delphi validation to explain quantitative outlier patterns and establish dashboard governance metrics. Rigor in Strand 2 is governed by Lincoln and Guba's trustworthiness criteria (member-checking, thick description, peer debriefing, and external audit trail). Integration occurs at the point of meta-inference through a joint display connecting quantitative SEM regression coefficients directly to emergent qualitative governance themes.

### 5.1 Sampling and Stratification Architecture

Strand 1 executes a two-wave longitudinal panel survey tracking undergraduate students enrolled in compulsory entrepreneurship modules across four distinct UMK faculties: Faculty of Entrepreneurship and Business (FKP, City Campus), Faculty of Creative Technology and Heritage (FTKW, Bachok Campus), Faculty of Agro-Based Industry (FIAT, Jeli Campus), and Faculty of Hospitality, Tourism and Wellness (FHP, City Campus). Statistical power calculation using G*Power 3.1 (effect size f^2 = 0.08, alpha = 0.05, power = 0.90) mandates a minimum sample size of N = 320. To accommodate an anticipated 25% longitudinal panel attrition rate across the 14-week academic semester, N = 450 students will be sampled via stratified multi-stage cluster sampling at Wave 0 (T0, semester commencement, week 1-2) and tracked through Wave 1 (T1, semester completion, week 13-14). This cohort is matched directly with administrative records from the UMK Centre for Entrepreneurship Education and Development (CEED) for N = 120 applicants actively participating in campus incubator programs.

### 5.2 Psychometric Instrumentation and Gestational Micro-Milestone Rubric

Empirical instruments synthesize validated multi-dimensional scales. Experiential entrepreneurship pedagogy is measured using an adapted 6-item scale \cite{lackeus2020comparing, kozlinska2020entrepreneurial}. Cognitive competencies (opportunity recognition, venture budgeting, and business model formulation) are operationalized via validated measures \cite{unger2006entrepreneurial, kozlinska2020entrepreneurial}. Non-cognitive competencies (entrepreneurial self-efficacy, ambiguity tolerance, and perseverance) are captured using established psychometric inventories \cite{voda2019impact, baltador2024design}. Perceived incubator support and mentorship quality are incorporated as contextual moderators \cite{hausberg2018business, bone2019impact, leitao2022business}, with prior family business background and personal venture experience included as demographic controls \cite{ndofirepi2017entrepreneurship, voda2019impact}.

To address the temporal compression between Wave 0 (T0) and Wave 1 (T1)—where formal venture registration (SSM) within a single 14-week semester carries severe zero-inflation risks—the dependent construct of Nascent Venture Gestation Milestones is operationalized as an objective cumulative behavioral milestone scale (ranging from 0 to 10 points) \cite{shehhi2026effect, clarke2025simulating}. Rather than relying solely on a binary venture registration variable, the scale awards calibrated points for intermediate gestational micro-milestones that capture varying gestation velocities across diverse disciplinary sectors:

1. Opportunity Identification and Problem-Solution Fit: Completion of customer discovery interview logs (>=10 validated prospective customer interviews) [1.0 point].
2. Conceptual Prototyping and Technical Verification: In digital and service contexts (FKP/FHP), wireframe or digital landing page creation; in physical/craft domains (FTKW), physical prototype sample; in agro-technology domains (FIAT), lab-scale formulation or biological culture batch test [1.5 points].
3. Proof-of-Concept & Market Testing: Functional MVP testing with documented user feedback iterations [1.5 points].
4. Regulatory & Formal Pipeline Engagement: Submission of business profile to CEED incubator intake or university seed pitch competition [1.5 points].
5. Commercial Formalization: Completion of formal business registration with SSM or local municipal trading license [2.0 points].
6. Transactional Viability: Acquisition of first non-subsidized paying customer and generation of audited commercial sales revenue [2.5 points].

**Solo Founder versus Multi-Student Venture Team Scoring Architecture:** In experiential coursework and incubator pipelines, students frequently establish collaborative venture teams (typically 3 to 5 members). To preserve measurement validity at both the individual human capital level and the venture execution level, the gestational micro-milestone rubric employs a dual-tracking nested protocol:
- Venture-Level Milestone Score ($M_{\text{venture}}$, 0–10 points): Tracks cumulative team milestones achieved by the nascent enterprise (e.g., prototype validation, CEED pitch submission, SSM registration, revenue).
- Individual Milestone Contribution Log ($C_{ij} \in [0.0, 1.0]$): Each student $i$ in venture team $j$ maintains an auditable task-contribution log, corroborated by peer evaluations and instructor milestone sign-offs across defined functional roles (e.g., product development, financial modeling, marketing discovery). For solo student founders, $C_{ij} = 1.0$. For multi-student teams, individual gestation scores are calculated as $S_{ij} = M_{\text{venture}, j} \times C_{ij}$. In parallel econometric testing, hierarchical linear modeling (HLM) and cluster-robust standard errors will account for the nesting of individual students within venture teams, preventing team-level aggregation bias.

For disciplinary sensitivity, gestational velocity is calibrated across sectors: digital service ventures (FKP/FHP) progress rapidly through customer discovery and online sales, whereas agro-based ventures (FIAT) and artisanal creative products (FTKW) exhibit extended incubation cycles due to biological gestation, raw material sourcing, and physical fabrication constraints. Econometrically, alongside continuous CB-SEM mediation modeling, a hurdle Poisson / zero-inflated negative binomial regression model will be fitted in R to test the structural transition from zero gestational actions to positive milestone counts, ensuring that low baseline SSM registration rates do not bias structural estimations.

### 5.3 Econometric Modeling, Self-Selection Diagnostics & Multi-Group Invariance Testing Protocol

Quantitative analysis employs SPSS 28 and AMOS/R (lavaan). Repeated-Measures MANOVA (RM-MANOVA) tests longitudinal shifts in competency retention across faculty clusters to achieve RO1. Covariance-Based Structural Equation Modeling (CB-SEM) with 5,000 bootstrap resamples evaluates measurement reliability (Cronbach's alpha > 0.70, composite reliability > 0.80), convergent validity (Average Variance Extracted > 0.50), discriminant validity via the Heterotrait-Monotrait ratio (HTMT < 0.85), and structural mediation and moderation pathways to achieve RO2. Common method variance is addressed through procedural temporal separation between T0 and T1, as well as Harman's single-factor test and unmeasured latent marker variable techniques.

**Econometric Endogeneity and Self-Selection Protocol:** A critical methodological concern is self-selection bias: students who apply to the CEED campus incubator pipeline ($N = 120$) may possess unobserved baseline motivation, prior entrepreneurial intent, or superior risk tolerance compared to general non-applicant students ($N = 330$). Estimating incubator moderating effects without correction would yield endogenous and biased path coefficients. To address this, a two-stage econometric identification strategy is implemented:
1. Propensity Score Matching (PSM): A probit selection model is estimated where incubator participation ($1 = \text{applicant}, 0 = \text{non-applicant}$) is regressed on exogenous baseline predictors measured at T0, including family business background, baseline self-efficacy, risk propensity, prior sales experience, gender, and cumulative GPA. Using nearest-neighbor matching with a tight caliper ($< 0.01$) without replacement and kernel matching with common support restrictions, balanced treatment and control sub-cohorts will be created, with post-match covariate balance verified via standardized mean differences ($< 0.05$).
2. Heckman Two-Step Selection Correction: To supplement PSM, a Heckman selection model will be estimated. In Step 1, the probit selection equation yields the Inverse Mills Ratio (IMR, $\lambda$). An instrumental variable (IV)—specifically, distance/accessibility of student residential college to campus incubation maker spaces and peer network incubator density—is included in the selection equation as an exclusion restriction (predicting incubator application without directly influencing individual course competency gains). In Step 2, the calculated IMR ($\lambda$) is inserted as a control regressor in the structural outcome models. Structural equation modeling will be tested both on matched cohorts and with Heckman-corrected specifications, ensuring endogeneity-robust parameter estimates.

To evaluate structural path equivalency across the four faculty cohorts (FKP, FTKW, FIAT, and FHP), a formal multi-group confirmatory factor analysis (MGCFA) and structural invariance protocol will be executed in AMOS/R across hierarchical levels:
1. Configural Invariance: Verifies whether the basic factor structure (number of constructs and pattern of indicator loadings) is identical across all four faculty cohorts without cross-group parameter constraints (evaluating Chi-square/df < 3.0, CFI > 0.90, RMSEA < 0.08, SRMR < 0.08).
2. Metric (Weak) Invariance: Constrains factor loadings to be invariant across the four faculty groups. Metric invariance is established if the change in comparative fit index is negligible (Delta CFI <= 0.010, Delta RMSEA <= 0.015), validating that students from diverse disciplines interpret the underlying competency constructs identically.
3. Scalar (Strong) Invariance: Constrains item intercepts to be invariant across faculties. Satisfying scalar invariance (Delta CFI <= 0.010) permits unbiased comparisons of latent factor means across business, agro-industry, creative heritage, and hospitality cohorts.
4. Structural Path Invariance: Constrains the structural regression paths (Pedagogy -> Competencies -> Gestation Milestones) across faculties. Chi-square difference tests (Delta Chi-square, p > 0.05) will determine whether experiential learning pathways operate equivalently or if faculty-specific contextual moderations emerge.

### 5.4 Qualitative Investigation, Joint Display Integration & Dashboard Prototyping

Strand 2 (Qualitative, priority weighting 40%) conducts semi-structured in-depth interviews with N = 20 purposively selected key informants (4 academic deans, 4 CEED incubator coordinators, 4 student venture founders, and 8 entrepreneurship lecturers across the four faculties). Textual data will be transcribed and analyzed in NVivo 14 using reflexive thematic analysis following Braun and Clarke's framework. Integration occurs via a mixed-methods joint display matrix directly linking CB-SEM structural coefficients to qualitative governance themes. Findings feed directly into agile prototyping of an interactive digital assessment dashboard using Python and Streamlit, containerized with Docker for institutional server deployment. The dashboard interface and indicator weighting will be validated via a two-round Delphi panel of 12 higher education entrepreneurship experts, targeting a consensus threshold of Kendall's W > 0.80 and System Usability Scale (SUS) > 75 to achieve RO3.

Institutional ethical approval will be secured from the Jawatankuasa Etika Penyelidikan Universiti Malaysia Kelantan (JEP-UMK) prior to data collection. To ensure rapid institutional processing in Month 1, digital copies of all participant information sheets, bilingual informed consent forms (Bahasa Melayu and English), and structured survey and interview protocols are fully pre-formatted and cataloged. Longitudinal respondent matching will utilize pseudo-anonymized identifier keys stored separately on an encrypted institutional cloud repository in strict compliance with the Malaysian Personal Data Protection Act (PDPA 2010). Qualitative interview participants will be assigned alphanumeric codes (e.g., KII-01, STU-04) to maintain total confidentiality.

### 5.5 Research Architecture & Operational Flowchart

![Detailed Research Methodology Flowchart](figures/research_flowchart.png)

```mermaid
flowchart TD
  subgraph Stage1["Stage 1: Inception & Baseline Calibration"]
    A1["Synthesize Theoretical Framework & Adapted Scales"] --> A2["Secure JEP-UMK Ethics Approval & Faculty Clearances"]
    A2 --> A3["Administer Wave 0 T0 Baseline Survey N=450 across FKP, FTKW, FIAT, FHP"]
  end
  subgraph Stage2["Stage 2: Longitudinal Tracking & Econometric Modeling"]
    A3 --> B1["Track Experiential Curricula & CEED Incubator Cohort"]
    B1 --> B2["Administer Wave 1 T1 Survey & Extract Micro-Milestone Logs"]
    B2 --> B3["Execute PSM/Heckman Correction, Multi-Group Invariance & CB-SEM Modeling"]
  end
  subgraph Stage3["Stage 3: Qualitative Investigation & Integration"]
    B3 --> C1["Conduct 20 In-Depth Key Informant Interviews"]
    C1 --> C2["Thematic Framework Analysis in NVivo 14"]
    B3 & C2 --> C3["Mixed-Methods Joint Display & Meta-Inference Integration"]
  end
  subgraph Stage4["Stage 4: Dashboard Prototyping & Impact Translation"]
    C3 --> D1["Develop Digital Assessment Dashboard Prototype Streamlit/Docker"]
    D1 --> D2["Execute 2-Round Expert Delphi Panel Validation N=12"]
    D2 --> D3["Deliver Institutional Policy White Paper & FRGS Proposal"]
    C3 & D2 --> D4["Submit 2 Manuscripts to Scopus/WoS Q1/Q2 Journals"]
  end
```

## 6. Project Schedule, Gantt Chart & Milestones

The program is organized into five structured phases executed over a 12-month timeline, incorporating four-month reporting checkpoints mandated by the UMK RMC Mission-Based Grant framework.

Phase 1 (Months 1-2): Program inception, immediate formal submission of pre-formatted ethics protocols to JEP-UMK to secure institutional clearance within Month 1, formalizing inter-faculty access protocols across FKP, FTKW, FIAT, and FHP, and pre-testing survey instruments (N = 30).
Phase 2 (Months 2-6): Administration of Wave 0 (T0) baseline survey across 450 undergraduate students (Months 2-3), curricular monitoring of experiential modules, and administration of Wave 1 (T1) post-course survey (Months 4-6).
Phase 3 (Months 6-9): Data cleaning, extraction of CEED campus incubator application and micro-milestone tracking records (N = 120), econometric modeling (PSM, Heckman diagnostics, RM-MANOVA, multi-group invariance, and CB-SEM), and conducting 20 qualitative key informant interviews (Months 7-9).
Phase 4 (Months 8-11): Mixed-methods integration via joint displays, preparation and submission of Manuscript #1 to a Scopus/WoS Q1/Q2 journal, software development of the digital assessment dashboard prototype in Python/Streamlit, and execution of the two-round Delphi consensus panel (Months 9-11). Rigorous synthesis of Phase 3 preliminary empirical outputs into the external grant dossier is scheduled for Months 10-11, ensuring internal peer review by the UMK RMC screening panel prior to the national FRGS cycle.
Phase 5 (Months 11-12): Submission of Manuscript #2 to a Scopus/WoS Q1/Q2 journal, delivery of the finalized institutional policy white paper to UMK executive leadership and KPT, submission of a joint external research grant proposal (FRGS), and final financial reconciliation submitted to RMC.

**MoHE FRGS Submission Cycle Contingency Synchronization:** The annual Ministry of Higher Education (KPT) Fundamental Research Grant Scheme (FRGS) national opening window typically opens during the first quarter of the calendar year (January–March). To ensure seamless alignment and avoid timing mismatches, the project team will package the preliminary empirical findings, econometric baseline results, and draft FRGS proposal narrative by Months 10–11 (October–November). This ensures the proposal dossier is fully finalized and pre-vetted by the UMK RMC internal grant screening committee ahead of Month 12, allowing submission either in Month 12 or immediately upon the formal opening of the MoHE national call portal without administrative delay.

### 6.1 Consortium Governance & Work Allocation

To ensure rigorous project governance and smooth execution across the multi-campus structure, a clear division of administrative and scientific responsibilities is formalized between Project 1 and Project 2:

| Consortium Role | Designated Personnel | Faculty Affiliation | Specific Operational Responsibilities & Deliverables |
|:--- |:--- |:--- |:--- |
| **Program Leader (Consortium Director)** | Associate Professor Dr. Lead Investigator | Faculty of Entrepreneurship and Business (FKP) | Overall scientific coordination, financial accountability to RMC, institutional liaison with KPT and CEED, co-supervision of Master's GRAs, synthesis of joint policy white paper, and submission of Manuscript #1. |
| **Next Appointed Leader (NAL)** | Senior Lecturer Dr. Succession Lead | Faculty of Creative Technology and Heritage (FTKW) | Strategic project co-direction, deputy governance, coordination of Bachok campus data collection, oversight of Delphi expert panel consensus rounds, leadership of FRGS external grant proposal preparation, and operational succession execution. |
| **Project 1 Leader** *(Pedagogical Competency Modeling)* | Senior Lecturer Dr. Quant Lead | Faculty of Agro-Based Industry (FIAT) | Direction of Strand 1 quantitative methodology, oversight of two-wave survey administration (T0 and T1, N=450), PSM/Heckman endogeneity corrections, multi-group invariance testing across faculties, hurdle and CB-SEM structural econometric modeling, and co-authoring Manuscript #1. |
| **Project 2 Leader** *(Incubator Governance & Dashboard Prototyping)* | Senior Lecturer Dr. Governance & Systems Lead | Faculty of Hospitality, Tourism and Wellness (FHP) | Direction of Strand 2 qualitative investigation (N=20 interviews), thematic framework analysis in NVivo, lead development and containerization of Streamlit/Docker digital assessment dashboard prototype, usability validation (SUS), and submission of Manuscript #2. |
| **Co-Researchers (5 Members per Project)** | Interdisciplinary Research Fellows (10 total) | FKP, FTKW, FIAT, FHP, and CEED | Faculty-level student cohort liaison, instrument translation and validation, interview transcript auditing, incubator micro-milestone validation, Delphi panel evaluation, and policy recommendations drafting. |

### 6.2 Implementation Timeline (Gantt Chart)

![Project Implementation Gantt Chart](figures/gantt_chart.png)

```mermaid
gantt
  title Project Schedule - UMK Strategic Consortium Grant (12 Months)
  dateFormat  YYYY-MM-DD
  axisFormat  %b (M%m)
  section Phase 1 - Ethics & Instrument
  Ethics Approval & Instrument Calibration (T1)       :a1, 2025-01-01, 2025-02-28
  section Phase 2 - Longitudinal Surveys
  Wave 0 Baseline Cohort Survey N=450 (T2)            :a2, 2025-02-01, 2025-03-31
  Curricular Monitoring & Wave 1 Survey (T3)          :a3, 2025-04-01, 2025-06-30
  section Phase 3 - Econometric & Qualitative
  PSM, Heckman & CB-SEM Modeling (T4)                 :a4, 2025-06-01, 2025-08-31
  Qualitative Stakeholder Interviews N=20 (T5)        :a5, 2025-07-01, 2025-09-30
  section Phase 4 - Integration & Prototyping
  Joint Display Synthesis & Q1 Manuscript 1 (T6)      :a6, 2025-08-01, 2025-10-31
  Dashboard Prototyping & Delphi Validation (T7)      :a7, 2025-09-01, 2025-11-30
  section Phase 5 - Policy & Grant Bids
  White Paper, Q1 Manuscript 2 & FRGS Bid Prep (T8)   :a8, 2025-11-01, 2025-12-31
  section Milestones
  M1 - Ethics & T0 Repository (M3)                     :milestone, m1, 2025-03-31, 0d
  M2 - Verified Econometric Model & PSM (M8)           :milestone, m2, 2025-08-31, 0d
  M3 - Manuscript #1 Submitted (M9)                    :milestone, m3, 2025-09-30, 0d
  M4 - Dashboard Prototype Tested (M11)                :milestone, m4, 2025-11-30, 0d
  M5 - Manuscript #2, White Paper & FRGS Bid (M12)     :milestone, m5, 2025-12-31, 0d
```

### 6.3 Key Project Milestones & Deliverables

![Project Milestones & KPI Roadmap](figures/milestones_roadmap.png)

| Milestone | Title | Target Period | Deliverables | KPI Contribution |
|:---: |:--- |:---: |:--- |:--- |
| **M1** | Ethical Clearance & Wave 0 Baseline Dataset Repository Established | Month 3 (Q1) | Official JEP-UMK ethics clearance certificate and verified Wave 0 database of 450 undergraduate baseline responses across 4 faculties. | Completed research foundation and data governance repository. |
| **M2** | Wave 1 Longitudinal Dataset & Structural Econometric Model Verified | Month 8 (Q3) | Validated 2-wave longitudinal panel dataset with complete PSM/Heckman diagnostics, CB-SEM structural econometric, and multi-group invariance report. | Methodological milestone achieving quantitative empirical verification. |
| **M3** | Submission of First High-Impact Q1/Q2 Journal Manuscript | Month 9 (Q3) | Peer-reviewed manuscript submission confirmation in an established Scopus/WoS Q1 or Q2 journal (e.g., Studies in Higher Education or Education + Training). | Minimum 1 Scopus/WoS Q1/Q2 journal manuscript submitted. |
| **M4** | Functional Digital Impact Assessment Dashboard Prototype Completed | Month 11 (Q4) | Interactive software prototype deployed on university staging server with user manual and Delphi validation documentation (SUS > 75). | Technological evaluation artifact delivered for institutional decision-makers. |
| **M5** | Second Q1/Q2 Manuscript Submission, Policy White Paper & Joint External Grant Bid | Month 12 (Q4) | Submission proof of Manuscript #2, finalized institutional policy white paper submitted to UMK RMC/KPT, and completed joint external research grant proposal (FRGS) synchronized with the MoHE national portal opening cycle. | Satisfied 100% of Mission-Based Grant KPIs: 2 Q1/Q2 manuscripts, 1 institutional policy paper, and 1 external grant submission. |

## 7. Expected Outcomes, KPIs & National/Academic Impact

This program delivers concrete scholarly, institutional, and policy outcomes directly satisfying and exceeding the mandatory KPIs for the UMK Mission-Based Grant (Geran Penyelidikan Strategik / Konsortium):

1. Scholarly Publications: A minimum of two (2) high-impact research articles submitted and published in Scopus/Web of Science (WoS) indexed journals in Quartile 1 (Q1) or Quartile 2 (Q2) within the fields of higher education and entrepreneurship (such as Studies in Higher Education or Education + Training). All published articles will carry the mandatory funding acknowledgement: 'Penyelidikan ini dibiayai oleh Universiti Malaysia Kelantan melalui Mission-Based Grant (kod geran: [kod geran])'.

2. External Grant Generation: Development and formal submission of one (1) joint external research grant proposal to the Ministry of Higher Education's Fundamental Research Grant Scheme (FRGS) or Prototype Research Grant Scheme (PRGS), utilizing baseline empirical findings, validated micro-milestone inventories, and psychometric scales generated by this project. Full dossier preparation in Months 10-11 ensures total readiness to synchronize with the MoHE annual grant opening window.

3. Human Capital and Talent Development: Mentorship and capacity building of two (2) full-time Graduate Research Assistants enrolled in Master's degree programs at UMK (one attached to Project 1 and one attached to Project 2), alongside the formal institutional leadership transition framework embedding the designated Next Appointed Leader (NAL) and early-career co-researchers across participating faculties.

4. Digital Innovation Artifact: An operational, interactive digital impact assessment dashboard prototype built in Python/Streamlit and Docker-containerized, providing university academic leaders with visual, multi-criteria tracking of student competency growth and venture gestation health.

5. Institutional and Policy Impact: Delivery of an empirical Policy White Paper titled 'Optimizing Higher Education Entrepreneurship Pipelines: Constructive Alignment from Experiential Learning to Campus Venture Incubation' submitted directly to UMK executive management, the Centre for Entrepreneurship Education and Development (CEED), and the Higher Education Department (JPT, KPT) to inform the National Entrepreneurship Policy 2030 (DKN 2030).

## 8. Budget Justification Summary

The requested budget totals exactly RM100,000.00, aligning strictly with the budget ceiling for the Geran Penyelidikan Strategik / Geran Penyelidikan Konsortium scheme. Expenditures are distributed across allowable UMK procurement vote codes without vote splitting, apportioned between Project 1 (Pedagogical Competency Modeling, RM52,000.00) and Project 2 (Incubator Governance and Dashboard Prototyping, RM48,000.00):

- Vot 11000 (Wages and GRA Remuneration): RM21,600.00. Monthly stipends for two full-time Master's Graduate Research Assistants at RM900.00/month per GRA for 12 months (GRA 1 for Project 1: RM10,800.00; GRA 2 for Project 2: RM10,800.00) to manage participant recruitment, longitudinal survey tracking across four campuses, qualitative transcription, and Delphi logistics.

- Vot 21000 (Travel and Transportation): RM12,400.00. Domestic travel expenses covering fuel, toll, and institutional vehicle mileage for inter-campus field administration across UMK Bachok, UMK Kota, and UMK Jeli (Project 1: RM6,400.00), as well as travel to Putrajaya and regional incubation hubs for stakeholder interviews, Delphi consensus meetings, and policy dissemination with the Ministry of Higher Education (Project 2: RM6,000.00).

- Vot 27000 (Research Supplies and Consumables): RM26,000.00. Fieldwork materials and token participation honorariums for two-wave longitudinal tracking across 450 undergraduate respondents across two survey rounds (450 students x RM20 total = RM9,000.00) to maintain panel retention above 80%, qualitative key informant interview tokens (20 stakeholders x RM100.00 = RM2,000.00), expert Delphi panel compensation honoraria across 2 rounds (12 experts x 2 rounds x RM150.00 = RM3,600.00), cloud survey software licensing (RM3,400.00), and research data storage / prototyping technical consumable kits (RM8,000.00).

- Vot 29000 (Professional and Special Services): RM40,000.00. Professional academic language editing and open-access article processing charges (APCs) for two Q1/Q2 Scopus/WoS manuscripts (RM22,000.00, budgeted at RM11,000.00 per manuscript), cloud computational server hosting, domain allocation, and containerized deployment for the interactive Streamlit dashboard prototype (RM10,000.00), and specialized statistical econometric / structural equation modeling workshop and independent external methodology auditing (RM8,000.00).

*Procedural Compliance Note on Vot 29000 (Journal APCs):* All open-access article processing charges (APCs) allocated under Vot 29000 strictly adhere to the UMK Research Management Centre (RMC) Publication Incentive and Co-Funding Guidelines. Budgeted amounts (RM11,000.00 per article) operate as institutional matching co-funding caps, targeted exclusively at peer-reviewed journals confirmed in Web of Science (Clarivate Analytics, JCR Q1/Q2) and Scopus. Where applicable, the research consortium will leverage institutional open-access publisher agreements and transformative discounts brokered through the Malaysian Higher Education Library Consortium (PERPUN) to reduce gross invoiced costs, ensuring maximum cost efficiency.

- Vot 35000 / Institutional Co-Financing: Existing UMK high-performance computing labs, office spaces, and core software infrastructures will be leveraged, maintaining Vot 35000 at zero direct charges to maximize direct operational research allocations. Total Program Budget requested: RM100,000.00.

### 8.1 Itemized Budget Breakdown

| Vote Code & Budget Category | Project 1 Allocation (RM) | Project 2 Allocation (RM) | Total Allocation (RM) | Itemized Justification & Operational Distribution |
|:--- |:---: |:---: |:---: |:--- |
| **Vot 11000**<br>(Talent / Postgraduate GRA) | 10,800.00 | 10,800.00 | 21,600.00 | Monthly stipends for 2 full-time Master's GRAs (RM900/month x 12 months x 2 GRAs). GRA 1 supports Project 1 longitudinal survey tracking, multi-campus respondent retention, and dataset management. GRA 2 supports Project 2 qualitative interview transcription, Delphi panel administration, and dashboard user testing. |
| **Vot 21000**<br>(Travel & Transportation) | 6,400.00 | 6,000.00 | 12,400.00 | Project 1: Domestic inter-campus travel mileage, fuel, and tolls connecting UMK Bachok, Kota, and Jeli for multi-wave survey administration and faculty coordination (RM6,400). Project 2: Travel to Putrajaya (KPT) and regional incubator sites for qualitative stakeholder interviews, Delphi focus groups, and policy white paper briefings (RM6,000). |
| **Vot 27000**<br>(Research Supplies & Consumables) | 14,000.00 | 12,000.00 | 26,000.00 | Project 1: Longitudinal survey participation incentives (450 students x RM20 over 2 waves = RM9,000), institutional survey software enterprise licensing (RM3,000), and research consumables (RM2,000). Project 2: Stakeholder interview incentives (20 x RM100 = RM2,000), Delphi expert consensus honoraria (12 experts x 2 rounds x RM150 = RM3,600), digital UI design kits, and cloud survey modules (RM6,400). |
| **Vot 29000**<br>(Professional & Special Services) | 20,800.00 | 19,200.00 | 40,000.00 | Project 1: APC co-funding for Manuscript #1 in Q1/Q2 WoS/Scopus journal compliant with UMK RMC caps (RM11,000), professional language editing (RM3,000), and advanced econometric modeling verification (RM6,800). Project 2: APC co-funding for Manuscript #2 in Q1/Q2 WoS/Scopus journal compliant with UMK RMC caps (RM11,000), cloud server hosting and containerization environment for Streamlit/Docker dashboard prototype (RM7,000), and technical proofreading/white paper graphic indexing (RM1,200). |
| **Total Requested Budget** | **52,000.00** | **48,000.00** | **100,000.00** | **Fully itemized RM100,000.00 consortium budget compliant with strategic ceiling.** |

## 9. Verified References Cited (`references.bib`)

- `[unger2006entrepreneurial]` (2006) — Entrepreneurial success: the role of human capital and learning
- `[tosta2026entrepreneurial]` (2026) — Entrepreneurial Skills, Human Capital, and the Future of Work: The Entrepreneurial Education as a Lifelong Learning Process
- `[anwar2021inspiring]` (2021) — Inspiring future entrepreneurs: The effect of experiential learning on the entrepreneurial intention at higher education
- `[kusumawijaya2024sustaining]` (2024) — SUSTAINING ENTREPRENEURIAL INTENTION WITH ENTREPRENEURIAL LEARNING, ENTREPRENEURIAL KNOWLEDGE, HUMAN CAPITAL
- `[kamaruzaman2026entrepreneurial]` (2026) — ENTREPRENEURIAL SKILLS DEVELOPMENT: EDUCATION CENTRES OR EXPERIENTIAL LEARNING? A REVIEW
- `[clarke2025simulating]` (2025) — Simulating Entrepreneurship: Developing Entrepreneurial Human Capital through Online Simulations
- `[grivokostopoulou2019examining]` (2019) — Examining the Impact of a Gamified Entrepreneurship Education Framework in Higher Education
- `[baltador2024design]` (2024) — Design Thinking in Education: Evaluating the Impact on Student Entrepreneurship Competencies
- `[lackeus2020comparing]` (2020) — Comparing the impact of three different experiential approaches to entrepreneurship in education
- `[kozlinska2020entrepreneurial]` (2020) — Entrepreneurial competencies and employment status of business graduates: the role of experiential entrepreneurship pedagogy
- `[arruti2020international]` (2020) — International entrepreneurship education for pre-service teachers: a longitudinal study
- `[voda2019impact]` (2019) — Impact of Personality Traits and Entrepreneurship Education on Entrepreneurial Intentions of Business and Engineering Students
- `[koape2024effect]` (2024) — THE EFFECT OF EXPERIENTIAL LEARNING ON ENTREPRENEURIAL COMPETENCIES AND BUSINESS PERFORMANCE
- `[razzak2026unlocking]` (2026) — Unlocking potential: entrepreneurial competencies and contextual challenges of women-owned SMEs in Pakistan
- `[karatasozkan2005university]` (2005) — University Incubators in the UK
- `[hausberg2018business]` (2018) — Business incubators and accelerators: a co-citation analysis-based, systematic literature review
- `[asghar2022scientometric]` (2022) — A Scientometric Analysis of University Business Incubators and Accelerators Based on 20 Year of Research
- `[isabelle2013factors]` (2013) — Key Factors Affecting a Technology Entrepreneur's Choice of Incubator or Accelerator
- `[bone2019impact]` (2019) — THE IMPACT OF BUSINESS ACCELERATORS AND INCUBATORS IN THE UK
- `[leitao2022business]` (2022) — Business Incubators, Accelerators, and Performance of Technology-Based Ventures: A Systematic Literature Review
- `[mattushek2022entrepreneurial]` (2022) — Entrepreneurial learning in business incubators and accelerators
- `[guerrero2021role]` (2021) — The role of incubators and accelerators in the Latin American entrepreneurship and innovation ecosystems
- `[galbraith2022guest]` (2022) — Guest Editorial: Incubators and Accelerators: Integrating Evolving Incubator Models and Learning from the Past
- `[wiradinata2019role]` (2019) — The Role of Curriculum and Incubator towards New Venture Creation in Information Technology
- `[shehhi2026effect]` (2026) — The Effect of Student Entrepreneurial Competencies on Entrepreneurial Gestation Behaviour: Exploring the Value of Experiential Learning and University-Industry Collaboration
- `[kamovich2017search]` (2017) — In Search of Alignment: A Review of Impact Studies in Entrepreneurship Education
- `[chhabra2021entrepreneurship]` (2021) — Entrepreneurship education and training in Indian higher education institutions: a suggested framework
- `[fayolle2006assessing]` (2006) — Assessing the impact of entrepreneurship education programmes: a new methodology
- `[rauch2014putting]` (2014) — Putting Entrepreneurship Education Where the Intention to Act Lies: An Investigation Into the Impact of Entrepreneurship Education on Entrepreneurial Behavior
- `[nabi2016impact]` (2016) — The Impact of Entrepreneurship Education in Higher Education: A Systematic Review and Research Agenda
- `[huangsaad2018entrepreneurship]` (2018) — Entrepreneurship Assessment in Higher Education: A Research Review for Engineering Education Researchers
- `[ndofirepi2017entrepreneurship]` (2017) — Entrepreneurship education and its impact on the entrepreneurship career intentions of vocational education students
- `[nabi2011graduate]` (2011) — Graduate entrepreneurship in the developing world: intentions, education and development
- `[singh2026education]` (2026) — Education Law and Institutional Policies Influencing Entrepreneurship and Business Development
- `[cihan2026policy]` (2026) — Policy-Enhanced Entrepreneurship Education in Türkiye
- `[rahmawati2026role]` (2026) — The Role of Entrepreneurship Education Policy on Empowering Students in Islamic Higher Education
- `[mohammad2022social]` (2022) — Social Entrepreneurship in Higher Education Institutions in Malaysia: Conceptual Framework
- `[ao2021south]` (2021) — Is South Africas Entrepreneurship Education Program Successful?: A Framework for Policy and Practice
- `[omoankhanlen2010framework]` (2010) — Framework for Entrepreneurship Education in Nigerian Higher Institutions of Learning
- `[nair2018handbook]` (2018) — Handbook of Research on Ethics, Entrepreneurship, and Governance in Higher Education
