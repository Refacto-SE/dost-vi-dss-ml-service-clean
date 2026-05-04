"""Raw textual templates for deterministic synthesis, sourced from SETUP Form 001."""

ASPECT_TEMPLATES: dict[str, list[str]] = {
    "marketing": [
        """
        A. Market Situation, product demand and supply
        B. Product specifications and product price
        C. Distribution channel (location/export)
        D. Competitors
        E. Existing Problems (if any)
        F. Market plans/strategies
        """
    ],
    "technological": [
        """
        A. Production Process
        • Process Flow of Production
        • Material Balance
        B. Existing Production Equipment
        C. Technical constraints on the production line and proposed S&T intervention
        Process/Existing Problem
        Manual processing leads to low output and high physical strain on workers.
        • Proposed skills upgrading / technical trainings
        Basic GMP and equipment operation training needed.
        Proposed S&T Intervention
        Acquisition of semi-automated processing equipment.
        Impact of Proposed Intervention
        D. Cost and specification of S&T Intervention Related Equipment
        Refer to attached quotations (not available).
        E. List of equipment fabricators (if any)
        Local fabricators in the city.
        F. Schedule of activities
        G. Expected Output / Impact (measured results)
        """
    ],
    "management": [
        """
        1. Organizational Chart
        2. Skills and expertise of employee
        3. Compensation
        C. Plant site or location (including vicinity map)
        D. Capacity, volume and cost of production
        E. Raw material/s used and sources of raw material
        """
    ],
    "socio_economic": [
        """
        State that the project will generate employment and improve livelihood for the owner and community, without specific numbers. The {sector} enterprise will also support local suppliers by buying raw materials from them.
        """
    ],
    "environmental": [
        """
        A. Volume of waste generated monthly
        B. Kinds of wastes
        C. Method of disposal
        """
    ],
    "financial": [
        """
        A. Financial capacity
        B. Financial constraints
        C. Cash flow/financial statement
        D. Budgetary requirement
        E. Proposed Refund Schedule
        3 years
        """
    ],
}
