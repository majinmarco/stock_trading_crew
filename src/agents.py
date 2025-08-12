from crewai import Agent
from tools.news import YFNewsTool
from tools.marketdata import FetchMarketDataTool
from tools.risk import RiskPolicyTool
from tools.broker import BrokerTool
from tools.journal import JournalTool

scout = Agent(
    role="Market Scout",
    goal="Turn raw events/news into actionable sentiment/context",
    backstory="Fast and headline‑poisoned, but accurate.",
    allow_delegation=False,
    verbose=True,
    tools=[YFNewsTool()],
)

quant = Agent(
    role="Number Cruncher",
    goal="Validate signals statistically and compute edges",
    backstory="Sleeps with z-scores under the pillow.",
    allow_delegation=False,
    verbose=True,
    tools=[FetchMarketDataTool()],
)

macro = Agent(
    role="Macro Oracle",
    goal="Adjust risk-on/off bias from macro regime",
    backstory="Lives on FRED and FOMC transcripts.",
    allow_delegation=False,
    verbose=True,
)

risk = Agent(
    role="Risk Manager",
    goal="Enforce guardrails and position sizing",
    backstory="Buzzkill, but saves accounts.",
    allow_delegation=False,
    verbose=True,
    tools=[RiskPolicyTool()],
)

strategist = Agent(
    role="Strategist",
    goal="Draft a concrete trade plan from the crew inputs",
    backstory="Calm under pressure, plans entries/exits.",
    allow_delegation=False,
    verbose=True,
)

executioner = Agent(
    role="Executioner",
    goal="Execute orders with minimal slippage",
    backstory="Silent, clinical, fill receipts only.",
    allow_delegation=False,
    verbose=True,
    tools=[BrokerTool()],
)

historian = Agent(
    role="Historian",
    goal="Journal trades and outcomes for learning",
    backstory="Keeps receipts and runs post-mortems.",
    allow_delegation=False,
    verbose=False,
    tools=[JournalTool()],
)
