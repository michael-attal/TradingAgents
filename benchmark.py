"""
Benchmark script for TradingAgents v0.2.2
Tests 3 symbols x 3 configs, measures execution time and saves results as JSON.
"""

import json
import sys
import time
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from tradingagents.graph.trading_graph import TradingAgentsGraph
from tradingagents.default_config import DEFAULT_CONFIG

SYMBOLS = ["AAPL", "NVDA", "BTC-USD"]

CONFIGS = {
    "budget": {
        "label": "Shallow + gpt-5-nano / gpt-5-nano",
        "quick_think_llm": "gpt-5-nano",
        "deep_think_llm": "gpt-5-nano",
        "max_debate_rounds": 1,
        "max_risk_discuss_rounds": 1,
    },
    "standard": {
        "label": "Medium + gpt-5-nano / gpt-5",
        "quick_think_llm": "gpt-5-nano",
        "deep_think_llm": "gpt-5",
        "max_debate_rounds": 3,
        "max_risk_discuss_rounds": 3,
    },
    "premium": {
        "label": "Deep + gpt-5-nano / gpt-5",
        "quick_think_llm": "gpt-5-nano",
        "deep_think_llm": "gpt-5",
        "max_debate_rounds": 5,
        "max_risk_discuss_rounds": 5,
    },
}

# Rough cost estimates per 1M tokens (input/output) for pricing
COST_PER_M_TOKENS = {
    "gpt-5-nano": {"input": 0.10, "output": 0.40},
    "gpt-5": {"input": 2.00, "output": 8.00},
}


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    """Rough cost estimate based on known pricing."""
    rates = COST_PER_M_TOKENS.get(model, {"input": 1.0, "output": 4.0})
    return (input_tokens / 1_000_000 * rates["input"]) + (
        output_tokens / 1_000_000 * rates["output"]
    )


def run_single(symbol: str, config_name: str, config_overrides: dict) -> dict:
    """Run a single analysis and return metrics."""
    config = DEFAULT_CONFIG.copy()
    config["llm_provider"] = "openai"
    config["quick_think_llm"] = config_overrides["quick_think_llm"]
    config["deep_think_llm"] = config_overrides["deep_think_llm"]
    config["max_debate_rounds"] = config_overrides["max_debate_rounds"]
    config["max_risk_discuss_rounds"] = config_overrides["max_risk_discuss_rounds"]

    today = str(date.today())
    result = {
        "symbol": symbol,
        "config": config_name,
        "label": config_overrides["label"],
        "date": today,
        "quick_llm": config["quick_think_llm"],
        "deep_llm": config["deep_think_llm"],
        "debate_rounds": config["max_debate_rounds"],
    }

    try:
        ta = TradingAgentsGraph(debug=False, config=config)
        start = time.time()
        final_state, decision = ta.propagate(symbol, today)
        elapsed = time.time() - start

        result["decision"] = decision
        result["duration_s"] = round(elapsed, 1)
        result["status"] = "success"

        # Estimate token usage from report lengths (rough proxy)
        total_chars = sum(
            len(str(final_state.get(k, "")))
            for k in final_state
            if isinstance(final_state.get(k), str)
        )
        est_output_tokens = total_chars // 4
        est_input_tokens = est_output_tokens * 3  # rough ratio

        result["est_input_tokens"] = est_input_tokens
        result["est_output_tokens"] = est_output_tokens
        result["est_cost_usd"] = round(
            estimate_cost(
                config["quick_think_llm"], est_input_tokens * 0.7, est_output_tokens * 0.7
            )
            + estimate_cost(
                config["deep_think_llm"], est_input_tokens * 0.3, est_output_tokens * 0.3
            ),
            4,
        )

    except Exception as e:
        result["status"] = "error"
        result["error"] = str(e)
        result["duration_s"] = 0
        result["decision"] = None

    return result


def main():
    print("=" * 70)
    print("TradingAgents v0.2.2 — Benchmark")
    print(f"Date: {date.today()}")
    print(f"Symbols: {', '.join(SYMBOLS)}")
    print(f"Configs: {', '.join(CONFIGS.keys())}")
    print("=" * 70)

    all_results = []
    total = len(SYMBOLS) * len(CONFIGS)
    count = 0

    for symbol in SYMBOLS:
        for config_name, config_overrides in CONFIGS.items():
            count += 1
            print(f"\n[{count}/{total}] {symbol} — {config_overrides['label']}")
            result = run_single(symbol, config_name, config_overrides)
            all_results.append(result)

            if result["status"] == "success":
                print(
                    f"  -> {result['decision']} in {result['duration_s']}s "
                    f"(est. ${result['est_cost_usd']:.4f})"
                )
            else:
                print(f"  -> ERROR: {result.get('error', 'unknown')}")

    # Save results
    output_path = Path("benchmark_results.json")
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {output_path}")

    # Summary table
    print("\n" + "=" * 70)
    print(f"{'Symbol':<10} {'Config':<12} {'Decision':<14} {'Time (s)':<10} {'Est. Cost':<10}")
    print("-" * 70)
    for r in all_results:
        if r["status"] == "success":
            print(
                f"{r['symbol']:<10} {r['config']:<12} {r['decision']:<14} "
                f"{r['duration_s']:<10} ${r['est_cost_usd']:.4f}"
            )
        else:
            print(f"{r['symbol']:<10} {r['config']:<12} {'ERROR':<14} {'—':<10} {'—':<10}")
    print("=" * 70)


if __name__ == "__main__":
    main()
