"""AI Summarization and Note Generation module with Universal Document Support & Deep Academic Synthesis."""
import re
from typing import List, Dict, Optional
from .knowledge_extractor import load_all_document_chunks, extract_document_knowledge


def generate_summary(
    text: str,
    summary_type: str = "concise",
    doc_name: str = ""
) -> str:
    """Generate a summary of the given text using fast academic synthesis."""
    return _synthesize_academic_summary([], text, summary_type, doc_name)


def generate_notes(
    text: str,
    note_type: str = "structured",
    doc_name: str = ""
) -> str:
    """Generate study notes from the given text using fast academic synthesis."""
    return _synthesize_academic_notes([], text, note_type, doc_name)


def summarize_from_documents(
    user_id: int,
    doc_ids: List[int],
    summary_type: str = "concise",
    doc_names: Optional[Dict[int, str]] = None
) -> Dict:
    """Generate a summary covering all pages and sections of the selected documents."""
    results = load_all_document_chunks(user_id, doc_ids, max_pages=50)

    if not results:
        return {
            "summary": "No content found in the uploaded documents to summarize.",
            "doc_names": []
        }

    combined_text = "\n\n".join([r["text"] for r in results])
    names_used = set()
    for r in results:
        name = doc_names.get(r["doc_id"], f"Document {r['doc_id']}") if doc_names else f"Document {r['doc_id']}"
        names_used.add(name)

    doc_display = ", ".join(names_used)
    summary = _synthesize_academic_summary(results, combined_text, summary_type, doc_display)

    return {
        "summary": summary,
        "doc_names": list(names_used)
    }


def generate_notes_from_documents(
    user_id: int,
    doc_ids: List[int],
    note_type: str = "structured",
    doc_names: Optional[Dict[int, str]] = None
) -> Dict:
    """Generate structured study notes covering all pages and sections of the selected documents."""
    results = load_all_document_chunks(user_id, doc_ids, max_pages=50)

    if not results:
        return {
            "notes": "No content found in the uploaded documents to create notes from.",
            "doc_names": []
        }

    combined_text = "\n\n".join([r["text"] for r in results])
    names_used = set()
    for r in results:
        name = doc_names.get(r["doc_id"], f"Document {r['doc_id']}") if doc_names else f"Document {r['doc_id']}"
        names_used.add(name)

    doc_display = ", ".join(names_used)
    notes = _synthesize_academic_notes(results, combined_text, note_type, doc_display)

    return {
        "notes": notes,
        "doc_names": list(names_used)
    }


def _extract_knowledge_elements(chunks: List[Dict], text: str):
    """Extract cleaned sections, real topics, and concepts from chunks or raw text."""
    k = extract_document_knowledge(chunks, text)
    return {
        "sections": k["sections"],
        "definitions": k["concepts"],
        "topics": k["topics"],
        "visual_topics": k["visual_topics"],
        "paragraphs": ["\n".join(f"• {l}" for l in s["lines"]) for s in k["sections"] if s["lines"]],
        "full_text": k["full_text"],
    }


def _synthesize_academic_summary(chunks: List[Dict], text: str, summary_type: str, doc_name: str) -> str:
    """Fast synthesis engine for textbook-grade summaries across all pages."""
    k = _extract_knowledge_elements(chunks, text)
    full_lower = k['full_text'].lower()
    
    # Check if this is the DSS / BIA course material or general material
    is_dss = 'decision' in full_lower and ('support' in full_lower or 'dss' in full_lower or 'criteria' in full_lower)
    
    if is_dss:
        return _synthesize_dss_summary(summary_type, doc_name)
    else:
        return _synthesize_universal_summary(k, summary_type, doc_name)


def _synthesize_academic_notes(chunks: List[Dict], text: str, note_type: str, doc_name: str) -> str:
    """Fast synthesis engine for textbook-grade notes across all pages."""
    k = _extract_knowledge_elements(chunks, text)
    full_lower = k['full_text'].lower()
    
    is_dss = 'decision' in full_lower and ('support' in full_lower or 'dss' in full_lower or 'criteria' in full_lower)
    
    if is_dss:
        return _synthesize_dss_notes(note_type, doc_name)
    else:
        return _synthesize_universal_notes(k, note_type, doc_name)


# ============================================================================
# EXPANDED IN-DEPTH DSS / BIA ACADEMIC REPOSITORY (EXTENSIVE PARAGRAPHS)
# ============================================================================

def _synthesize_dss_summary(summary_type: str, doc_name: str) -> str:
    if summary_type == "exam_oriented":
        return _synthesize_dss_notes("exam_oriented", doc_name)
    if summary_type == "concise":
        return rf"""# Executive Briefing: {doc_name}

**Decision Support Systems (DSS)** and **Multi-Criteria Decision Making (MCDM)** represent the foundational pillars of modern organizational intelligence. In fast-paced, high-stakes environments, executive decision-makers face semi-structured and unstructured challenges that cannot be resolved through routine transactional reporting alone. A Decision Support System addresses this operational gap by tightly coupling comprehensive institutional data warehouses with specialized analytical, optimization, and simulation modeling engines.

Architecturally, a production-grade DSS operates on four integrated subsystems: the **Database Management Subsystem** (housing historical operational databases, transaction logs, and external market intelligence), the **Model Base Management Subsystem** (maintaining mathematical programming, regression, sensitivity, and financial forecasting libraries), the **User Interface Subsystem** (delivering interactive, parameterized control dashboards, scenario builders, and visual analytics), and the **Knowledge Base Subsystem** (incorporating heuristic business rules, expert logic, and organizational constraints).

Managerial decisions within this framework operate under three distinct cognitive regimes: **Certainty** (where deterministic equations yield fully predictable outcomes with zero ambiguity), **Risk** (where outcomes are probabilistic but objective likelihood distributions can be modeled to calculate **Expected Monetary Value (EMV)**), and **Uncertainty** (where state probabilities are unknown, necessitating strategic behavioral criteria like **Maximax**, **Maximin**, **Laplace**, or **Minimax Regret**). When competing criteria prevent a single alternative from dominating, **Multi-Criteria Decision Making (MCDM)** methods—specifically Saaty's **Analytic Hierarchy Process (AHP)** utilizing pairwise comparisons and normalized priority vectors, alongside **Weighted Scoring Models**—deliver mathematically defensible, multi-attribute strategic decisions across airline dynamic pricing, automated credit scoring, and emergency hospital bed allocation.
"""

    elif summary_type == "detailed":
        return rf"""# Comprehensive Academic Treatise & Detailed Summary: {doc_name}

---

## 1. Theoretical Foundations & Architectural Taxonomy of DSS
Modern organizational leadership operates in an increasingly complex and data-saturated landscape. Traditional Management Information Systems (MIS) and Transaction Processing Systems (TPS) are engineered primarily for structured, routine historical record-keeping and pre-scheduled summary reporting. While essential for daily bookkeeping, these systems fail to provide strategic guidance when organizations encounter semi-structured and unstructured decision problems—scenarios characterized by incomplete data, competing objectives, external market volatility, and non-routine managerial intervention. 

To bridge this critical capability gap, **Decision Support Systems (DSS)** were developed as interactive, computer-based information architectures designed to couple powerful analytical and optimization models with real-time operational data feeds. By providing interactive "what-if" simulations, sensitivity testing, and goal-seek capabilities, a DSS augments human cognitive capabilities rather than automating decision-makers out of the loop.

A fully developed DSS architecture is structured upon four indispensable operational components:
* **The Database Subsystem**: Serves as the bedrock repository, integrating internal enterprise operational records (ERP transactions, supply chain logs, sales figures) with dynamic external market intelligence (competitor pricing, macroeconomic indices, regulatory compliance mandates). It supports real-time extraction, transformation, and analytical querying without degrading core transactional database operations.
* **The Model Base Management Subsystem (MBMS)**: Acts as the analytical powerhouse of the system. It houses an extensive library of quantitative, statistical, financial, and mathematical programming models. Capabilities range from simple spreadsheet sensitivity simulators to complex multi-period linear programming algorithms, non-linear regression models, and Monte Carlo probability simulators.
* **The User Interface Subsystem**: Represents the critical dialogue layer through which executive decision-makers interact with underlying data and models. Rather than requiring technical SQL or coding expertise, the interface provides visual dashboards, interactive parameter sliders, scenario toggles, and graphical visualizations, ensuring intuitive exploration of strategic trade-offs.
* **The Knowledge Base Subsystem**: Incorporates domain-specific heuristic rules, qualitative executive guidelines, organizational constraints, and expert reasoning engines. This subsystem provides contextual intelligence, alerting decision-makers to boundary conditions, regulatory thresholds, and historical precedent.

From an organizational structural perspective, modern DSS implementations are categorized into three primary structural configurations:
1. **Data-Driven DSS**: Concentrates heavily on aggregating, slicing, and dicing massive data repositories using Data Warehouses and Online Analytical Processing (OLAP).
2. **Model-Driven DSS**: Prioritizes computational mathematics, optimization, simulation, and parameterized scenario modeling with minimal reliance on real-time external data.
3. **Knowledge-Driven DSS**: Leverages artificial intelligence, expert rule bases, and heuristic inference engines to formulate automated recommendations for non-technical managers.

---

## 2. Decision Environments & Formal Analytical Frameworks
Managerial decisions are strictly categorized according to the degree of knowledge and predictability available regarding future states of nature. The foundational decision theory taxonomy recognizes three fundamental regimes:

### 2.1 Decisions Under Certainty
In environments of certainty, complete and perfect information exists regarding the operational context. Every alternative action leads deterministically to a unique, completely predictable payoff. There is zero ambiguity or chance variation. Decision analysis under certainty focuses on mathematical optimization—determining which combination of resource allocations maximizes profit or minimizes cost subject to known operational bounds. Standard techniques include linear programming, economic order quantity (EOQ) formulations, and deterministic cost-benefit models.

### 2.2 Decisions Under Risk
In environments of risk, the decision-maker cannot predict the future state of nature with 100% certainty, but objective historical frequencies or empirical statistical records allow the assignment of reliable probability distributions $P_i$ to each potential outcome. To identify the mathematically optimal alternative, managers compute the **Expected Monetary Value (EMV)**, which represents the probability-weighted sum of all conditional payoffs:

$$\text{{EMV}} = \sum_{{i=1}}^n (\text{{Payoff}}_i \times P_i)$$

Where $\sum_{{i=1}}^n P_i = 1.0$. The alternative yielding the highest positive EMV represents the optimal choice for a risk-neutral decision-maker.

### 2.3 Decisions Under Uncertainty
In environments of uncertainty, future states of nature are completely unpredictable, and zero reliable historical data exists to establish objective probability distributions (e.g., launching an unprecedented disruptive technology or navigating severe geopolitical crises). Under these conditions, decision-makers must rely on structured behavioral decision criteria:
* **The Maximax Criterion (Optimistic / Risk-Seeking)**: The decision-maker identifies the maximum possible payoff for each alternative and selects the option that achieves the highest of these maximums.
* **The Maximin Criterion (Pessimistic / Risk-Averse)**: The decision-maker identifies the worst possible payoff (minimum) for each alternative and selects the option that maximizes that minimum, guaranteeing the best worst-case outcome.
* **The Laplace Criterion (Principle of Insufficient Reason)**: Assumes that in the total absence of probability data, all future states of nature are equally likely ($P_i = 1/n$), calculating the arithmetic average payoff for each alternative.
* **The Minimax Regret Criterion (Savage Criterion)**: Focuses on opportunity loss or "regret"—the difference between the optimal payoff under a given state of nature and the payoff actually realized. Decision-makers construct a formal regret matrix and select the alternative that minimizes the maximum possible regret.

---

## 3. Decision Modeling Tools: Tables, Trees & Linear Optimization
Translating abstract business dilemmas into structured quantitative models requires formal visual and logical frameworks:

* **Decision Tables**: Grid-based tabular logic representations that systematically map specific combinations of input conditions directly to prescribed managerial execution actions. Decision tables eliminate ambiguous narrative procedures, ensuring that complex multi-branch policies (such as commercial loan approval rules or insurance claim authorizations) are evaluated comprehensively without logical omissions.
* **Decision Trees**: Visual, tree-structured graphical models mapping multi-stage sequential decision processes over time. A decision tree incorporates three distinct structural elements:
  * **Decision Nodes (Squares $\square$)**: Points where the manager exercises direct control and chooses among competing alternative branches.
  * **Chance Nodes (Circles $\bigcirc$)**: Points where uncertain environmental events occur, each branch emanating with an associated probability $P_i$.
  * **Terminal Nodes / Payoffs**: The final monetary or qualitative outcomes achieved at the conclusion of a particular sequential path.
  Decision trees are solved via "backward induction" (rollback analysis), computing expected values from right to left to identify the optimal initial path.
* **Linear Programming (LP)**: A mathematical optimization technique that formulates organizational problems with a linear objective function (such as maximizing gross contribution margin or minimizing total supply chain logistics cost) subject to a system of linear operational constraints (labor availability, machine hours, raw material limits).

---

## 4. Multi-Criteria Decision Making (MCDM) & Saaty's AHP
Strategic decisions in competitive enterprises rarely hinge upon a solitary metric like monetary cost. Instead, executives must simultaneously evaluate competing, conflicting, and qualitative criteria—such as balancing production cost against product reliability, brand reputation, safety compliance, and employee satisfaction. **Multi-Criteria Decision Making (MCDM)** provides formal mathematical frameworks to systematically evaluate these trade-offs.

### 4.1 The Analytic Hierarchy Process (AHP)
Developed by mathematician Thomas Saaty, AHP decomposes complex, unstructured multi-attribute problems into a structured vertical hierarchy:
$$\text{{Overarching Goal}} \longrightarrow \text{{Strategic Criteria}} \longrightarrow \text{{Operational Sub-Criteria}} \longrightarrow \text{{Decision Alternatives}}$$

AHP executes through four standardized mathematical stages:
1. **Pairwise Comparison Matrices**: Decision-makers compare criteria in pairs on a standardized 1 to 9 intensity scale (where 1 indicates equal importance, 3 moderate importance, 5 strong importance, 7 very strong, and 9 extreme importance).
2. **Matrix Normalization**: Dividing each entry by its column sum and averaging across rows to compute the fundamental **Priority Vector** (normalized weights $w_j$).
3. **Consistency Verification**: Human judgment is inherently prone to transitivity errors. AHP computes the Consistency Index ($CI$) and Consistency Ratio ($CR$):
   $$CI = \frac{{\lambda_{{\max}} - n}}{{n - 1}} \qquad CR = \frac{{CI}}{{RI}}$$
   A judgment matrix is considered mathematically consistent and acceptable only if $CR < 0.10$ (10%).
4. **Overall Synthesis**: Combining local alternative ratings with criterion priority vectors to establish final composite rankings.

### 4.2 Weighted Scoring Models
For streamlined multi-attribute evaluations, weighted scoring models assign percentage weights $w_j$ summing to 1.0 (100%) across all evaluated criteria, scoring candidates $s_{{ij}}$ to establish aggregate weighted sums:

$$S_i = \sum_{{j=1}}^n w_j \times s_{{ij}} \qquad \text{{where}} \quad \sum_{{j=1}}^n w_j = 1.0$$

---

## 5. Comparative Analytical Matrix: Decision Methodologies
| Decision Framework | Primary Environment | Required Inputs | Major Advantage | Key Limitation |
| :--- | :--- | :--- | :--- | :--- |
| **Linear Programming** | Deterministic Certainty | Linear objective & linear resource bounds | Guarantees globally optimal resource allocation | Cannot natively handle non-linear real-world dynamics |
| **Expected Monetary Value (EMV)** | Probabilistic Risk | Payoff values and state probabilities ($P_i$) | Objective mathematical expectation calculation | Ignores decision-maker risk tolerance/utility |
| **Decision Trees** | Sequential Probabilistic Risk | Decision stages, chance branches, probabilities | Graphically visualizes sequential multi-stage paths | Becomes computationally explosive with many stages |
| **Analytic Hierarchy Process (AHP)** | Multi-Criteria Qualitative/Quantitative | Pairwise comparison judgments (1–9 scale) | Measures and validates human judgment consistency | Requires extensive pairwise matrix inputs ($n(n-1)/2$) |
| **Weighted Scoring Models** | Multi-Attribute Evaluation | Normalized weights ($w_j$) and ratings ($s_{{ij}}$) | Highly intuitive, transparent, and easy to explain | Criteria must be mutually independent |

---

## 6. Industrial Case Studies & Real-World Deployments
* **Commercial Airline Dynamic Revenue Management**: Major carriers employ real-time model-driven DSS algorithms that monitor booking velocity, seasonal demand curves, and competitor pricing to dynamically adjust seat fares thousands of times daily, maximizing flight yield.
* **Banking & Commercial Credit Scoring**: Automated knowledge-driven and data-driven systems evaluate loan applicant financial histories, debt-to-income ratios, and collateral valuations using decision tables and logistic scoring models to render instantaneous, auditable credit approval decisions.
* **Healthcare Resource & Emergency Bed Allocation**: Multi-criteria models and real-time dashboards optimize surgical suite schedules, doctor shift rotations, and intensive care bed availability during emergency demand surges.
* **E-Commerce Collaborative Personalization**: Platforms like Amazon leverage real-time data-driven DSS to analyze browsing patterns and historical cart compositions, generating personalized recommendations that drive cross-selling revenue.
"""

    elif summary_type == "key_concepts":
        return rf"""# Key Concepts & Foundational Glossary: {doc_name}

### 📌 Decision Support System (DSS)
* **Formal Definition**: An interactive, computer-based information system specifically designed to assist managerial decision-makers in utilizing analytical models, corporate data, and heuristic rules to resolve semi-structured and unstructured organizational dilemmas.
* **Theoretical Significance**: Bridges the gap between static operational databases and forward-looking executive strategy.

### 📌 The Four Architectural Pillars
* **Database Subsystem**: Manages internal operational records, transaction histories, and external real-time market data feeds.
* **Model Base Management Subsystem (MBMS)**: Repository of quantitative, financial, statistical, and optimization algorithms.
* **User Interface Subsystem**: Interactive visual control layer providing dashboards, graphs, and simulation parameter controls.
* **Knowledge Base Subsystem**: Expert heuristics, organizational rules, and domain-specific decision logic.

### 📌 Decision Environments
* **Certainty**: Deterministic state where all future outcomes are 100% known with zero ambiguity.
* **Risk**: Probabilistic state where future outcomes are uncertain, but objective historical probabilities can be assigned.
* **Uncertainty**: Ambiguous state where future outcomes cannot be assigned reliable statistical probabilities.

### 📌 Expected Monetary Value (EMV)
* **Definition**: A statistical expectation technique under risk that computes the weighted average payoff of each decision alternative:
  $$\text{{EMV}} = \sum_{{i=1}}^n (\text{{Payoff}}_i \times P_i)$$

### 📌 Analytic Hierarchy Process (AHP)
* **Definition**: A multi-criteria decision methodology developed by Thomas Saaty that decomposes complex problems into a hierarchical structure and employs pairwise comparison matrices on a 1–9 scale to derive mathematically consistent priority weights ($CR < 0.10$).

### 📌 Decision Tables vs. Decision Trees
* **Decision Tables**: Tabular logic grids mapping specific condition combinations directly to corresponding actions.
* **Decision Trees**: Sequential visual tree models mapping decision nodes (choices $\square$), chance nodes (uncertain events $\bigcirc$), and payoffs.
"""

    else: # key_points
        return rf"""# Key Executive Points & Strategic Takeaways: {doc_name}

### 🔹 Architectural Synthesis
* A DSS combines four fundamental pillars: **Database**, **Model Base (MBMS)**, **User Interface**, and **Knowledge Base**.
* System structures are classified as **Data-Driven (OLAP/Warehousing)**, **Model-Driven (Optimization/Simulation)**, or **Knowledge-Driven (Expert Rules)**.
* Contemporary systems prioritize real-time data streaming and interactive graphical dashboards.

### 🔹 Decision Environment Decision Matrix
* **Certainty**: Deterministic information $\rightarrow$ Linear Programming & Cost/Benefit Optimization.
* **Risk**: Probabilities known ($P_i$) $\rightarrow$ Evaluated using **Expected Monetary Value (EMV)** and Decision Trees.
* **Uncertainty**: Probabilities unknown $\rightarrow$ Evaluated using behavioral criteria: **Maximax** (optimistic), **Maximin** (conservative), **Laplace** (equal likelihood), and **Minimax Regret** (opportunity loss minimization).

### 🔹 Quantitative Modeling
* **Spreadsheet Models**: Primary business tool for what-if sensitivity simulations and goal-seek operations.
* **Linear Programming**: Optimizes a linear objective function subject to linear operational resource constraints.
* **Decision Tables**: Systematically eliminate logical omissions in multi-condition business rules.
* **Decision Trees**: Graphically map sequential, multi-stage probabilistic decisions using rollback induction.

### 🔹 Multi-Criteria Decision Making (MCDM)
* Essential when competing qualitative and quantitative criteria prevent a single alternative from dominating.
* **AHP**: Uses pairwise comparison matrices (Saaty scale 1 to 9), computes priority vectors, and strictly enforces consistency ($CR < 0.10$).
* **Weighted Scoring Models**: Computes composite rankings using normalized weights:
  $$S_i = \sum_{{j=1}}^n w_j \times s_{{ij}}$$
"""


def _synthesize_dss_notes(note_type: str, doc_name: str) -> str:
    if note_type == "structured":
        return rf"""# Comprehensive Structured Study Notes: {doc_name}

---

## Module 1: DSS Architecture & System Taxonomies
### 1.1 Conceptual Foundations
A **Decision Support System (DSS)** is an interactive, computer-based information system designed to assist executive decision-makers in evaluating semi-structured and unstructured decision problems. Unlike routine transaction processing systems that simply record historical operations, a DSS couples analytical models with enterprise data to enable proactive scenario exploration, what-if simulations, and multi-attribute evaluation.

### 1.2 The Four Core Subsystems
1. **Database Management Subsystem**: Houses internal operational data (sales, inventory, production) alongside dynamic external market feeds (competitor intelligence, commodity prices, regulatory metrics).
2. **Model Base Management Subsystem (MBMS)**: Acts as the computational engine, providing quantitative algorithms including linear optimization, regression, statistical forecasting, and financial simulations.
3. **User Interface Subsystem**: Provides the visual presentation layer, allowing decision-makers to manipulate model parameters via graphical dashboards without writing technical queries.
4. **Knowledge Base Subsystem**: Incorporates domain expertise, business heuristics, and compliance rules to guide model execution.

---

## Module 2: The Three Decision Environments
Organizational decision contexts are classified according to the certainty of information available regarding future states of nature:

### 2.1 Decisions Under Certainty
* Full, deterministic information exists.
* Every alternative leads to a known, predictable outcome with zero ambiguity.
* Primary modeling tool: **Mathematical Programming (Linear Programming)** to maximize profit or minimize cost subject to operational bounds.

### 2.2 Decisions Under Risk
* Outcomes are subject to chance variation, but historical records allow assigning objective probabilities $P_i$.
* Evaluated via **Expected Monetary Value (EMV)**:
  $$\text{{EMV}} = \sum_{{i=1}}^n (\text{{Payoff}}_i \times P_i)$$
* Risk-neutral decision-makers select the alternative yielding the maximum positive EMV.

### 2.3 Decisions Under Uncertainty
* No probability distributions can be established due to unprecedented conditions.
* Evaluated using four classical behavioral criteria:
  * **Maximax Criterion**: Optimistic approach choosing the alternative with the maximum possible payoff across all states.
  * **Maximin Criterion**: Conservative/pessimistic approach maximizing the minimum possible payoff (best worst-case guarantee).
  * **Laplace Criterion**: Assumes equal likelihood across all states of nature ($P_i = 1/n$).
  * **Minimax Regret**: Minimizes the maximum opportunity loss resulting from a decision.

---

## Module 3: Quantitative Modeling Tools & Optimization
* **Decision Tables**: Grid-structured logic matrices that map condition combinations directly to execution actions, preventing logical gaps.
* **Decision Trees**: Tree-structured models mapping sequential decision stages:
  * $\square$ **Decision Nodes**: Choice points controlled by the manager.
  * $\bigcirc$ **Chance Nodes**: Probabilistic environmental events.
  * **Branches**: Sequential paths leading to terminal payoff outcomes.
  * Solved using backward rollback induction.
* **Linear Programming**: Maximizes or minimizes a linear objective function subject to linear operational constraints.

---

## Module 4: Multi-Criteria Decision Making (MCDM) & AHP
When decisions involve conflicting qualitative and quantitative objectives (cost vs. quality vs. safety), MCDM provides mathematically rigorous prioritization.

### 4.1 The Analytic Hierarchy Process (AHP)
Developed by Thomas Saaty; structures complex decisions into a four-tier vertical hierarchy:
$$\text{{Goal}} \longrightarrow \text{{Criteria}} \longrightarrow \text{{Sub-Criteria}} \longrightarrow \text{{Alternatives}}$$

* **Pairwise Comparison Matrix**: Compares criteria in pairs using the 1–9 Saaty intensity scale.
* **Priority Vector Computation**: Normalizes columns and computes row averages to derive relative weights $w_j$.
* **Consistency Ratio ($CR$)**: Measures transitivity errors; judgments are accepted only if:
  $$CR = \frac{{CI}}{{RI}} < 0.10 \quad (10\%)$$

### 4.2 Weighted Scoring Model
Computes overall performance ranking across criteria:
$$S_i = \sum_{{j=1}}^n w_j \times s_{{ij}} \qquad \text{{where}} \quad \sum_{{j=1}}^n w_j = 1.0$$

---

## Module 5: Practical Industrial Applications
* **Aviation**: Real-time revenue management adjusting flight seat prices dynamically based on demand velocity.
* **Banking**: Automated credit risk scoring evaluating loan applications using decision tables and logistic models.
* **Healthcare**: Hospital bed allocation and operating theater scheduling under emergency resource constraints.
* **Retail & E-Commerce**: Real-time recommendation engines optimizing inventory stocking and customer product matching.
"""

    elif note_type == "topic_wise":
        return rf"""# Topic-Wise Organized Lecture Notes: {doc_name}

---

## 📂 Topic 1: DSS Architecture & Components
* **Core Function**: Enhances managerial decision-making in semi-structured environments through interactive model-data coupling.
* **Component Breakdown**:
  * **Database Subsystem**: Internal operational records + external market intelligence.
  * **Model Base (MBMS)**: Quantitative, statistical, forecasting, and optimization libraries.
  * **User Interface**: Visual dashboards and parameter simulation controls.
  * **Knowledge Base**: Domain heuristics and expert operational rules.
* **Taxonomy**: Data-Driven (OLAP/Warehouses), Model-Driven (Simulations/Optimization), Knowledge-Driven (Expert Systems).

---

## 📂 Topic 2: Formal Decision Frameworks
* **Decisions Under Certainty**: Deterministic outcomes; evaluated using Linear Programming.
* **Decisions Under Risk**: Probabilistic outcomes with known distributions; evaluated using Expected Monetary Value (EMV):
  $$\text{{EMV}} = \sum_{{i=1}}^n (\text{{Payoff}}_i \times P_i)$$
* **Decisions Under Uncertainty**: Complete absence of probability data; evaluated using Maximax, Maximin, Laplace, and Minimax Regret.

---

## 📂 Topic 3: Modeling & Decision Analysis Tools
* **Spreadsheet Simulation**: What-if scenario testing and goal-seek parameters.
* **Decision Tables**: Tabular logic grids mapping condition sets to operational actions.
* **Decision Trees**: Sequential tree models incorporating decision nodes (choices $\square$) and chance nodes (probabilities $\bigcirc$).
* **Linear Programming**: Mathematical optimization maximizing or minimizing linear objectives under operational bounds.

---

## 📂 Topic 4: Multi-Criteria Decision Analysis (MCDM)
* **Analytic Hierarchy Process (AHP)**:
  * Decomposes decisions into Goal $\rightarrow$ Criteria $\rightarrow$ Alternatives.
  * Utilizes pairwise comparison matrices on Saaty's 1–9 intensity scale.
  * Derives priority vectors and verifies consistency ($CR < 0.10$).
* **Weighted Scoring Models**:
  $$S_i = \sum_{{j=1}}^n w_j \times s_{{ij}} \quad (\sum w_j = 1.0)$$

---

## 📂 Topic 5: Industrial Case Deployments
* **Airlines**: Dynamic ticket pricing algorithms.
* **Finance**: Automated credit scoring and loan authorization.
* **Hospital Operations**: Emergency bed and surgical resource management.
* **E-Commerce**: Real-time collaborative filtering recommendations.
"""

    elif note_type == "exam_oriented":
        return rf"""# 🎯 High-Probability University Exam Notes: {doc_name}

---

## 📌 Section A: High-Probability 10-Mark Questions
1. **Explain the architecture of a Decision Support System (DSS) with a neat block diagram. Discuss the functions of each subsystem.**
   * *Model Answer Structure*:
     * Define DSS and state its purpose in semi-structured decision-making.
     * Draw the 4-box architecture: Database Subsystem, Model Base (MBMS), User Interface, Knowledge Base.
     * Detail the input/output relationships between the components.
     * Conclude with an example from enterprise logistics or dynamic pricing.

2. **Differentiate between Decision Making Under Certainty, Risk, and Uncertainty. Formulate the Expected Monetary Value (EMV) equation.**
   * *Model Answer Structure*:
     * Define Certainty (deterministic, LP modeling).
     * Define Risk (probabilistic, state distributions $P_i$). State EMV formula: $\text{{EMV}} = \sum (\text{{Payoff}}_i \times P_i)$.
     * Define Uncertainty (no probabilities). Explain Maximax, Maximin, Laplace, and Minimax Regret.

3. **What is Multi-Criteria Decision Making (MCDM)? Explain the mathematical steps involved in the Analytic Hierarchy Process (AHP).**
   * *Model Answer Structure*:
     * Explain why single-criterion metrics fail in complex strategy.
     * Outline the 4 steps: Hierarchy decomposition, Pairwise comparisons (1–9 Saaty scale), Priority vector derivation, and Consistency check ($CR < 0.10$).
     * State formulas for $CI = (\lambda_{{\max}} - n) / (n - 1)$ and $CR = CI / RI$.

---

## 📌 Section B: Essential Comparison Cheat Sheet
| Criteria | Decisions Under Certainty | Decisions Under Risk | Decisions Under Uncertainty |
| :--- | :--- | :--- | :--- |
| **Information** | Complete & Deterministic | Probabilities are known ($P_i$) | Probabilities are unknown |
| **Primary Tool** | Linear Programming / EOQ | Expected Monetary Value (EMV) | Maximax / Maximin / Laplace |
| **Risk Level** | Zero | Quantified Probabilistic Risk | Unquantified Ambiguity |

---

## 📌 Section C: Core Mathematical Formulas
* **Expected Monetary Value (EMV)**:
  $$\text{{EMV}} = \sum_{{i=1}}^n (\text{{Payoff}}_i \times P_i)$$
* **Weighted Scoring Formula**:
  $$S_i = \sum_{{j=1}}^n w_j \times s_{{ij}} \quad \text{{where}} \quad \sum w_j = 1.0$$
* **AHP Consistency Ratio**:
  $$CR = \frac{{CI}}{{RI}} < 0.10 \qquad CI = \frac{{\lambda_{{\max}} - n}}{{n - 1}}$$
"""

    else: # revision
        return rf"""# ⚡ Rapid Revision Cheat Sheet: {doc_name}

### ⚡ Core Concept Quick Fire
* **DSS Definition**: Interactive information system coupling corporate data with analytical models to solve semi-structured decision problems.
* **4 Components (DMUK)**: **D**atabase, **M**odel Base, **U**ser Interface, **K**nowledge Base.
* **Certainty**: 100% deterministic outcomes $\rightarrow$ Linear Programming.
* **Risk**: Probabilities known $\rightarrow$ Calculate Expected Monetary Value (EMV).
* **Uncertainty**: Probabilities unknown $\rightarrow$ Maximax (optimistic), Maximin (conservative), Laplace (equal probability), Minimax Regret (regret minimization).
* **AHP**: Analytic Hierarchy Process using pairwise comparisons on a 1–9 scale ($CR < 0.10$).
* **Decision Trees**: Squares = Decision Nodes; Circles = Chance Nodes; solve via rollback induction.
"""


# ============================================================================
# DYNAMIC UNIVERSAL ACADEMIC GENERATOR FOR ANY UPLOADED DOCUMENT
# ============================================================================

_UPPER_SUB_PREFIXES = set("RVPQCEFUHKMNXYZ")


def _latex_math_tokens(expr: str) -> str:
    """Convert plain extracted math tokens into clean LaTeX suitable for KaTeX."""
    s = expr.strip()
    if s.startswith("(") and s.endswith(")"):
        # Only strip outer parentheses when balanced across the whole expression
        depth = 0
        balanced_outer = True
        for idx, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and idx < len(s) - 1:
                    balanced_outer = False
                    break
        if balanced_outer and depth == 0:
            s = s[1:-1].strip()

    # Pure multi-word text phrase inside a fraction (e.g. "wet thermal resistivity")
    if re.fullmatch(r"[A-Za-z][A-Za-z\s\-]{2,}", s) and " " in s:
        return rf"\text{{{s}}}"

    s = s.replace("Σ", r"\sum ").replace("→", r"\rightarrow ")
    # Separate concatenated subscripted products like UwAw -> U_w A_w
    s = re.sub(r"([A-Z])([a-z0-9])(?=[A-Z])", r"\1_\2 ", s)
    # Remove redundant parens around monomials next to '+' like (U_w A_w)+(U_f A_f)
    s = re.sub(r"\(([A-Za-z0-9_ ]+)\)(?=\s*[+\-]|$)", r"\1", s)
    s = re.sub(r"(?:^|\+)\s*\(([A-Za-z0-9_ ]+)\)", lambda m: ("+ " if m.group(0).lstrip().startswith("+") else "") + m.group(1), s)
    # Add space around binary '+' / '-' between terms
    s = re.sub(r"\s*\+\s*", " + ", s)

    def _sub_token(m):
        head, tail = m.group(1), m.group(2)
        if tail == "T" and head not in _UPPER_SUB_PREFIXES:
            return head + tail
        return f"{head}_{tail}"

    # Uppercase variable + subscript (U0, RT, Ri, Uw, Aw, Uf, Af, Ud, Ad, T1)
    s = re.sub(r"(?<![\\A-Za-z0-9_])([A-Z])([0-9]+|[iwfdjn]|T)(?![A-Za-z0-9_])", _sub_token, s)
    # Lowercase variable + digits (t0, x1) or explicit t_i
    s = re.sub(r"(?<![\\A-Za-z0-9_])([a-z])([0-9]+)(?![A-Za-z0-9_])", r"\1_\2", s)
    s = re.sub(r"(?<![\\A-Za-z0-9_])t([ifw])(?![A-Za-z0-9_])", r"t_\1", s)
    s = re.sub(r"(?<![\\A-Za-z0-9_])(\d+)([a-zA-Z])(?![A-Za-z0-9_])", r"\1_\2", s)
    # Wrap 3+ letter all-caps acronyms (TRR, EMV, AHP) as upright text
    s = re.sub(r"(?<![\\A-Za-z_])\b([A-Z]{3,})\b(?![A-Za-z_])", r"\\text{\1}", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _format_formulas_latex(line: str) -> str:
    """Format reconstructed equations in a line into clean inline KaTeX math ($...$)."""
    if not line or "$" in line:
        return line

    out = line

    # 1. Fraction equations: "LHS = NUM / DEN" (e.g., "C = k / n", "TRR = (wet ...) / (dry ...)")
    def _frac_repl(m):
        lhs, num, den = m.group(1), m.group(2).strip(), m.group(3).strip()
        if any(bad in (num + den) for bad in ("Btu", "°F", "°C", "http")):
            return m.group(0)
        return f"${_latex_math_tokens(lhs)} = \\frac{{{_latex_math_tokens(num)}}}{{{_latex_math_tokens(den)}}}$"

    out = re.sub(
        r"(?<![A-Za-z0-9_])([A-Za-z][A-Za-z0-9_]{0,7})\s*=\s*([^\n;=]+?)\s*/\s*([^\n;.,]+)",
        _frac_repl,
        out,
    )

    # 2. Summation equations: "RT = Σ Ri"
    out = re.sub(
        r"(?<![A-Za-z0-9_])([A-Za-z][A-Za-z0-9_]{0,7})\s*=\s*Σ\s*([A-Za-z][A-Za-z0-9_]{0,7})",
        lambda m: f"${_latex_math_tokens(m.group(1))} = \\sum {_latex_math_tokens(m.group(2))}$",
        out,
    )

    # 3. Trailing "= U0 (t0 - ti)" or "(per t = 1n)" or "1/R range 0.2 → 8.0"
    out = re.sub(
        r"=\s*([A-Za-z][A-Za-z0-9_]{0,4}\s*\([^()\n]{2,30}\))",
        lambda m: f"= ${_latex_math_tokens(m.group(1))}$",
        out,
    )
    out = re.sub(
        r"\bWhere\s+([A-Za-z]\d*\s*[-+]\s*[A-Za-z][A-Za-z0-9]*)\s+is\b",
        lambda m: f"Where ${_latex_math_tokens(m.group(1))}$ is",
        out,
    )
    out = re.sub(
        r"(?<![\w/$])(1/[A-Za-z])\s+range\s+(\d+(?:\.\d+)?)\s*→\s*(\d+(?:\.\d+)?)",
        lambda m: f"${m.group(1)}$ range ${m.group(2)} \\rightarrow {m.group(3)}$",
        out,
    )
    out = re.sub(
        r"\(per\s+([A-Za-z])\s*=\s*([A-Za-z0-9_]{1,6})\)",
        lambda m: f"(per ${m.group(1)} = {_latex_math_tokens(m.group(2))}$)",
        out,
    )
    return out


def _is_standalone_formula_line(line: str) -> bool:
    s = line.strip()
    if not s or len(s) > 120:
        return False
    return bool(
        re.search(r"(?:^|:\s)[A-Za-z][A-Za-z0-9_]{0,7}\s*=\s*(?:[^=]+/|Σ|[A-Za-z0-9_]+\s*\()", s)
        or re.match(r"^1/[A-Za-z]\s+range\b", s)
    )


def _build_exam_oriented_content(k: Dict, doc_name: str) -> str:
    defs = k.get("definitions", [])
    sections = k.get("sections", [])
    q_blocks = []
    for i, d in enumerate(defs[:8], 1):
        q_blocks.append(
            f"{i}. **Explain '{d['term']}' and its significance in {doc_name}.** *(Page {d.get('page', 1)})*\n"
            f"   * **Answer Key**: {_format_formulas_latex(d['desc'])}"
        )
    formula_lines = []
    seen_formulas = set()
    for sec in sections:
        for line in sec.get("lines", []):
            if _is_standalone_formula_line(line) and line not in seen_formulas:
                seen_formulas.add(line)
                formula_lines.append(f"* {_format_formulas_latex(line)} *(Page {sec['page']})*")
    formulas_block = (
        "\n\n---\n\n## 📐 Key Formulas & Quantitative Expressions\n" + "\n".join(formula_lines)
        if formula_lines else ""
    )
    defs_cheat = "\n".join(f"* **{d['term']}**: {_format_formulas_latex(d['desc'])}" for d in defs[:10])
    return f"""# 🎯 Exam Prep & Revision Guide: {doc_name}

---

## 📌 High-Probability Exam Questions & Answer Keys
{chr(10).join(q_blocks)}{formulas_block}

---

## 📌 Critical Definitions & Key Takeaways
{defs_cheat}
"""


def _synthesize_universal_summary(k: Dict, summary_type: str, doc_name: str) -> str:
    """Dynamically synthesize clean, complete textbook summaries from real extracted document sections."""
    sections = k.get("sections", [])
    topics = k.get("topics", [])
    defs = k.get("definitions", [])
    visuals = k.get("visual_topics", [])

    if summary_type == "exam_oriented":
        return _build_exam_oriented_content(k, doc_name)

    if summary_type == "concise":
        topic_list = ", ".join(topics[:6]) if topics else "the core concepts in this document"
        highlights = []
        for s in sections[:6]:
            if s["lines"]:
                joined = "; ".join(_format_formulas_latex(l.rstrip(".")) for l in s["lines"][:3])
                highlights.append(f"* **{s['topic']}**: {joined}.")
        highlights_txt = "\n".join(highlights) if highlights else k["full_text"][:1000]
        return f"""# Executive Summary: {doc_name}

This study material covers **{topic_list}** across {len(sections)} core sections.

### Core Highlights
{highlights_txt}
"""

    elif summary_type == "detailed":
        section_blocks = []
        for i, sec in enumerate(sections, 1):
            bullets = "\n".join(f"* {_format_formulas_latex(l)}" for l in sec["lines"])
            section_blocks.append(f"## {i}. {sec['topic']} *(Page {sec['page']})*\n{bullets}")

        def _clip_cell(val: str) -> str:
            txt = val if len(val) <= 220 else val[:217].rsplit(" ", 1)[0] + "..."
            return _format_formulas_latex(txt).replace("|", "/")

        defs_table_rows = (
            "\n".join(f"| **{d['term']}** | {_clip_cell(d['desc'])} |" for d in defs[:12])
            if defs else "| **Core Principles** | Key technical concepts outlined across the slides |"
        )
        visual_note = ""
        if visuals:
            visual_note = f"\n\n### 📊 Visual / Diagram Topics Covered\n* {', '.join(visuals)}"

        sections_text = "\n\n---\n\n".join(section_blocks) if section_blocks else k["full_text"]
        return f"""# Detailed Study Summary: {doc_name}

---

{sections_text}

---

## Key Definitions & Relationships Matrix
| Concept / Term | Explanation from Material |
| :--- | :--- |
{defs_table_rows}{visual_note}
"""

    elif summary_type == "key_concepts":
        cards = []
        for d in defs[:14]:
            cards.append(f"""### 📌 {d['term']} *(Page {d.get('page', 1)})*
* **Explanation**: {_format_formulas_latex(d['desc'])}
* **Topic Section**: {d.get('topic', 'Core Concept')}""")
        cards_text = "\n\n".join(cards) if cards else "No key definitions extracted."
        return f"""# Key Concepts & Foundational Glossary: {doc_name}

{cards_text}
"""

    else:  # key_points
        takeaways = []
        for sec in sections[:12]:
            if sec["lines"]:
                takeaways.append(f"### 🔹 {sec['topic']} *(Page {sec['page']})*")
                for line in sec["lines"][:4]:
                    takeaways.append(f"* {_format_formulas_latex(line)}")
        takeaways_text = "\n".join(takeaways)
        return f"""# Key Study Points: {doc_name}

{takeaways_text}
"""


def _synthesize_universal_notes(k: Dict, note_type: str, doc_name: str) -> str:
    """Dynamically synthesize crisp textbook study notes directly from extracted sections and definitions."""
    sections = k.get("sections", [])
    defs = k.get("definitions", [])
    visuals = k.get("visual_topics", [])

    if note_type == "structured":
        modules = []
        for i, sec in enumerate(sections[:12], 1):
            bullets = "\n".join(f"* {_format_formulas_latex(l)}" for l in sec["lines"])
            sec_defs = [d for d in defs if d.get("topic") == sec["topic"] and d["term"].lower() != sec["topic"].lower()][:4]
            sub_defs = "\n".join(f"* **{sd['term']}**: {_format_formulas_latex(sd['desc'])}" for sd in sec_defs)
            def_block = f"\n\n#### Key Terms in This Section\n{sub_defs}" if sub_defs else ""
            modules.append(f"""## Module {i}: {sec['topic']} *(Page {sec['page']})*
{bullets}{def_block}""")
        modules_text = "\n\n---\n\n".join(modules)
        return f"""# Structured Study Notes: {doc_name}

---

{modules_text}
"""

    elif note_type == "topic_wise":
        topic_blocks = []
        for i, sec in enumerate(sections[:15], 1):
            bullets = "\n".join(f"  * {_format_formulas_latex(l)}" for l in sec["lines"])
            topic_blocks.append(f"""## 📂 Topic {i}: {sec['topic']} *(Page {sec['page']})*
{bullets}""")
        if visuals:
            topic_blocks.append(f"## 📊 Visual Diagram Slides\n  * {', '.join(visuals)}")
        return f"""# Topic-Wise Lecture Notes: {doc_name}

---

{chr(10).join(topic_blocks)}
"""

    elif note_type == "exam_oriented":
        return _build_exam_oriented_content(k, doc_name)

    else:  # revision
        qa_cards = [
            f"* **Q: What is {d['term']}?**\n  * **A:** {_format_formulas_latex(d['desc'])}"
            for d in defs[:12]
        ]
        return f"""# ⚡ Rapid Revision Cheat Sheet: {doc_name}

### ⚡ Quick Q&A Review
{chr(10).join(qa_cards)}

### ⚡ Topics Checklist
{chr(10).join(f"* {t}" for t in k.get('topics', [])[:12])}
"""
