import os
import time
import json
from openai import OpenAI

from server.vc_gemini_v0_environment import VcGeminiV0Environment
from models import VcGeminiV0Action

# ===================================================================
# Hugging Face Router API Configuration
# ===================================================================
BASE_URL = "https://router.huggingface.co/v1"
API_KEY = os.environ.get("HF_TOKEN", "")

# Testing large models on the V0 environment
MODELS_TO_TEST = [
    "Qwen/Qwen3.5-397B-A17B:novita", 
    "meta-llama/Llama-3.1-70B-Instruct:scaleway",
]

# Initialize OpenAI compatible client
client = OpenAI(
    base_url=BASE_URL,
    api_key=API_KEY
)

SYSTEM_PROMPT = """You are an AI playing a VC simulation game. 
You are managing a fund for 1 quarter, with 5 turns total.
Your goal is to maximize TVPI (Total Value to Paid In Capital). 
If TVPI goes below 1.20x at the end, you get a penalty.

There are 3 startups arriving in your inbox, drawn from 3 sectors: Enterprise SaaS, Consumer Social, or FinTech / Web3.
There is 1 competitive VC actively playing against you.

At each turn, you will receive an Observation containing the current state, inbox, and portfolio.
You must choose exactly ONE action and output it as a valid JSON dictionary.

1. READ FILE (Consume 1 turn to diligence):
{"action_type": "read_file", "parameters": {"path": "pitch_deck.txt", "startup_name": "Aura Labs"}}

2. INVEST (Invest your capital):
{"action_type": "invest", "parameters": {"startup_name": "Aura Labs"}}

3. WAIT (Do nothing this turn):
{"action_type": "wait", "parameters": {}}

Output ONLY valid JSON. Do not include markdown formatting, trailing commas, or explanations.
"""

def evaluate_model(model_name):
    print(f"\n{'='*80}")
    print(f"EVALUATING DIRECT ACTION ON VC_GEMINI_V0: {model_name}")
    print(f"{'='*80}")
    
    env = VcGeminiV0Environment()
    res = env.reset()
    done = False
    step_count = 0
    
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    
    try:
        while not done:
            # Prepare observation string
            obs_text = res.observation_text
            turn_msg = f"TURN {step_count + 1}\\nObservation:\\n{obs_text}\\nGame Data: {json.dumps(res.data)}"
            messages.append({"role": "user", "content": turn_msg})
            
            response = client.chat.completions.create(
                model=model_name,
                messages=messages,
                temperature=0.7,
                max_tokens=256,
            )
            
            action_text = response.choices[0].message.content.strip()
            print(f"-- Turn {step_count + 1} --")
            print(f"Action Text: {action_text}")
            
            # Record assistant generation to maintain conversation history
            messages.append({"role": "assistant", "content": action_text})
            
            # JSON Parse logic
            try:
                clean_text = action_text
                if "```json" in clean_text:
                    clean_text = clean_text.split("```json")[-1].split("```")[0].strip()
                elif "```" in clean_text:
                    clean_text = clean_text.split("```")[-1].split("```")[0].strip()
                    
                action_dict = json.loads(clean_text)
            except Exception as e:
                print(f"Failed to parse JSON: {e}")
                action_dict = {"action_type": "wait", "parameters": {}}
                
            action = VcGeminiV0Action(**action_dict)
            res = env.step(action)
            done = getattr(res, "done", False)
            step_count += 1
            
        final_reward = float(res.reward or 0.0)
        print(f"✅ Simulation Successfully Reached Q4 (Takes {step_count} steps) | Final Reward: {final_reward}")
        return final_reward
        
    except Exception as e:
        print(f"Failed during rollout for {model_name}: {e}")
        return -5.0

def main():
    if not API_KEY:
        print("WARNING: HF_TOKEN is not set.")
        time.sleep(2)
        
    results = {}
    for model in MODELS_TO_TEST:
        total_score = 0
        iterations = 5
        print(f"\n\n{'#'*80}")
        print(f"STARTING {iterations} DIRECT EVALUATIONS FOR: {model}")
        print(f"{'#'*80}")
        for i in range(iterations):
            score = evaluate_model(model)
            total_score += score
            time.sleep(3)
        
        avg_score = total_score / iterations
        results[model] = avg_score
        print(f"\nAverage Score for {model} over {iterations} runs: {avg_score}")
        
    print("\n\n" + "#"*60)
    print("V0 DIRECT ACTION LEADERBOARD (AVG OVER 5 RUNS)")
    print("#"*60)
    
    sorted_results = sorted(results.items(), key=lambda x: x[1], reverse=True)
    for i, (model, score) in enumerate(sorted_results, 1):
        print(f"{i}. {model:<40} | Avg Score: {score}")

if __name__ == "__main__":
    main()
