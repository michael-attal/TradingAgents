"""
Test script for TradingAgents v0.2.2
Runs a single analysis on AAPL with gpt-5-nano (quick) + gpt-5 (deep).
"""

import sys
import time
from datetime import date

from dotenv import load_dotenv

load_dotenv()

from tradingagents.graph.trading_graph import TradingAgentsGraph
from tradingagents.default_config import DEFAULT_CONFIG


def main():
    config = DEFAULT_CONFIG.copy()
    config["llm_provider"] = "openai"
    config["quick_think_llm"] = "gpt-5-nano"
    config["deep_think_llm"] = "gpt-5"
    config["max_debate_rounds"] = 1  # Keep shallow for a quick test
    config["max_risk_discuss_rounds"] = 1

    print("=" * 60)
    print("TradingAgents v0.2.2 — Test Analysis")
    print("=" * 60)
    print(f"Ticker:     AAPL")
    print(f"Date:       {date.today()}")
    print(f"Quick LLM:  {config['quick_think_llm']}")
    print(f"Deep LLM:   {config['deep_think_llm']}")
    print(f"Debate:     {config['max_debate_rounds']} round(s)")
    print("=" * 60)

    try:
        ta = TradingAgentsGraph(debug=True, config=config)
    except Exception as e:
        print(f"\n[ERROR] Failed to initialize graph: {e}")
        sys.exit(1)

    start = time.time()
    try:
        final_state, decision = ta.propagate("AAPL", str(date.today()))
    except Exception as e:
        elapsed = time.time() - start
        print(f"\n[ERROR] Analysis failed after {elapsed:.1f}s: {e}")
        if "quota" in str(e).lower() or "rate" in str(e).lower():
            print("[HINT] Check your OpenAI API quota/billing.")
        sys.exit(1)

    elapsed = time.time() - start

    print("\n" + "=" * 60)
    print("RESULT")
    print("=" * 60)
    print(f"Decision:  {decision}")
    print(f"Duration:  {elapsed:.1f}s")
    print("=" * 60)

    # Print key reports
    for key in ("market_report", "news_report", "fundamentals_report", "investment_plan", "final_trade_decision"):
        value = final_state.get(key, "")
        if value:
            print(f"\n--- {key.upper().replace('_', ' ')} ---")
            print(value[:500] + ("..." if len(value) > 500 else ""))


if __name__ == "__main__":
    main()
