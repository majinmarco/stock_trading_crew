from agents import scout, quant, macro, risk, strategist, executioner, historian
from crewai import Task

sentiment_analysis_task = Task(
    name="Analyze Event Sentiment",
    description="Given an event (price or news), extract/compute sentiment & context for {symbol}.",
    expected_output="Sentiment score and bullet context",
    agent=scout,
)
quant_analysis_task = Task(
    name="Quant Analysis",
    description="For {symbol}, pull OHLCV & indicators and validate setup.",
    expected_output="Edge score 0-1 with metrics",
    agent=quant,
)
macro_bias_task = Task(
    name="Macro Bias Evaluation",
    description="Evaluate macro backdrop and give bias multiplier and caution flags.",
    expected_output="Bias multiplier and caution flags",
    agent=macro,
)
trade_plan_task = Task(
    name="Trade Plan Draft",
    description="Synthesize trade plan for {symbol} with direction, entry, stop, targets, size.",
    expected_output="JSON trade plan",
    agent=strategist,
)
risk_check_task = Task(
    name="Risk Check & Finalize",
    description="Apply risk policy to finalize executable orders.",
    expected_output="Approved order objects",
    agent=risk,
)
execute_orders_task = Task(
    name="Execute Orders",
    description="Send approved orders to broker and return fill status.",
    expected_output="Order IDs and status",
    agent=executioner,
)
journal_trade_task = Task(
    name="Journal Trade",
    description="Record event, plan, orders, and immediate post-trade context.",
    expected_output="Confirmation of record persistence",
    agent=historian,
)
