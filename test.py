from text2sql import text2sql_agent
import pprint

initial_state = {
    "question": "What is the total revenue of *3 recharge types in January 2026 and it's greater than *3 recharge types revenue in Decemeber 2025?",
}

print("🚀 Starting Text-to-SQL Workflow...")

try:
    for event in text2sql_agent.stream(initial_state, {"recursion_limit": 15}):
        for node_name, state_update in event.items():
            print("-" * 40)
            pprint.pprint(state_update)
            print("-" * 40)
            
except Exception as e:
    print(f"\n❌ Workflow failed or hit recursion limit: {e}")