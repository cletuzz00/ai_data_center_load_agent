Here’s a paper-friendly breakdown of what each block is doing.

### 1. User
The process starts with the **user**, who provides the data-center design requirements in natural language. The user may also provide an optional optimization target, such as a desired power level in megawatts.

### 2. Requirements Agent
The **Requirements Agent** interprets the user’s natural-language request and converts it into a structured representation of the design problem. Its role is to remove ambiguity and identify the technical parameters needed downstream.

### 3. DataCenterSpec
The extracted requirements are stored in **DataCenterSpec**. This acts as the authoritative structured specification for the design task, containing parameters such as capacity, electrical constraints, operating assumptions, and other design requirements.

### 4. ObjectiveSpec — optional
The **ObjectiveSpec** captures an optional optimization target supplied by the user, such as a command-line target power value. It defines what the optimization loop should preferentially improve or match.

### 5. Feasibility Checker
The **Feasibility Checker** examines the structured specification before any code is generated. It verifies whether the requested design can satisfy fundamental engineering and system constraints.

If the specification is feasible, the workflow proceeds to code generation. If not, execution stops at **infeasible_stop**, avoiding unnecessary computation.

---

## Code and Test Generation

### 6. Programmer Agent
The **Programmer Agent** converts the validated specification into an initial executable implementation of the data-center model or control strategy.

### 7. baseline.py
The output of the Programmer Agent is the initial implementation, represented as **baseline.py**. This becomes the starting solution for later optimization.

### 8. Designer Agent
The **Designer Agent** examines the baseline implementation and the specification to determine how the solution should be tested. Its purpose is to translate design requirements into verifiable conditions.

### 9. pytest suite
The Designer Agent produces a **pytest test suite**. These tests check whether generated candidates satisfy the required functional and engineering behavior. The tests are passed to the optimization orchestrator together with the baseline implementation.

---

## Optimization Loop

### 10. Optimization Orchestrator
The **Optimization Orchestrator** manages the iterative search process. It coordinates candidate execution, validation, evaluation, diagnosis, and code modification.

It also decides which candidate should be evaluated next.

### 11. Code Executor
The **Code Executor** runs the current implementation or candidate solution under the required workload or simulation conditions.

### 12. load_profile.csv
Execution produces a **load profile**, stored here as `load_profile.csv`. This contains the operational behavior of the candidate over time and provides the quantitative data needed for validation and scoring.

### 13. Electrical Validator
The **Electrical Validator** checks the generated load profile against electrical and engineering constraints.

For example, it can determine whether a candidate remains within allowable operating limits or violates required design rules.

### 14. score_metrics_violations
The results of validation are converted into **metrics and violation scores**. These provide a quantitative representation of candidate quality and constraint satisfaction.

This information is used both during optimization and later during final candidate selection.

### 15. Objective Evaluator
The **Objective Evaluator** compares the candidate's measured behavior against the optional optimization objective.

For example, if the requested objective is to approach a specific target load, this component measures how closely the candidate achieves that target.

### 16. Judge Agent
The **Judge Agent** interprets the validation results, objective score, tests, and other performance information to assess the current candidate.

Its purpose is not simply to calculate a score, but to determine whether the candidate is acceptable, requires improvement, or exhibits specific weaknesses.

### 17. Analyzer Agent
The **Analyzer Agent** diagnoses why a candidate performs well or poorly.

It identifies:
- constraint violations,
- failed tests,
- inefficient behavior,
- opportunities for improvement,
- and likely causes of poor objective performance.

Based on this analysis, it either requests another modification or signals that the optimization process should stop.

### 18. PCoder Agent
When improvement is required, the **PCoder Agent** modifies the implementation using the Analyzer Agent's feedback.

The modification may repair an error, address a constraint violation, or improve the optimization objective.

### 19. next_candidate.py
The updated implementation becomes **next_candidate.py**.

This candidate is sent back to the Code Executor, creating the iterative optimization loop:

**Execute → Validate → Evaluate → Analyze → Modify → Execute again**

The loop continues until the Analyzer determines that further iteration is unnecessary or a stopping condition is reached.

---

## Candidate Selection and Delivery

### 20. Candidate Selector
Once optimization stops, the **Candidate Selector** compares the available candidate solutions.

It uses information such as:
- validation metrics,
- constraint violations,
- objective performance,
- and candidate execution results.

Its output is the candidate selected for final delivery.

### 21. selected_candidate
The chosen implementation is stored as the **selected candidate**. This becomes the authoritative code artifact that will be included in the final package.

### 22. Summarizer Agent
The **Summarizer Agent** converts the technical optimization results into a human-readable explanation.

It uses the selected candidate and its associated performance metrics to describe what the system produced and how it performed.

### 23. narrative_summary
The generated explanation is stored as the **narrative summary**.

Importantly, this summary is descriptive rather than authoritative. It explains the result but does not replace the executable candidate or measured outputs.

### 24. Finalizer
The **Finalizer** assembles all authoritative outputs.

It combines:
- the selected candidate,
- its execution/load profile,
- and supporting information.

The narrative summary may also be included, but it is treated as **non-authoritative documentation** rather than the source of truth.

### 25. Authoritative Final Package
The final result is the **Authoritative Final Package**.

This is the complete deliverable produced by the workflow and contains the validated implementation and the evidence required to support it.

