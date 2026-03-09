import sys
import json
from server.vc_gemini_v0_environment import VcGeminiV0Environment
from models import VcGeminiV0Action

# Directly instantiate the environment for fast local testing!
env = VcGeminiV0Environment()

def extract_function(text):
    if text.count("```") >= 2:
        first = text.find("```") + 3
        second = text.find("```", first)
        fx = text[first : second].strip()
        fx = fx.removeprefix("python\n").removeprefix("python\r\n")
        fx = fx[fx.find("def"):]
        if fx.startswith("def vc_strategy(observation):"): 
            return fx
    return None

def strategy_succeeds(completions, **kwargs):
    scores = []
    
    for completion in completions:
        text_str = completion[0]["content"] if isinstance(completion, list) else completion
        function = extract_function(text_str)
        
        if function is None:
            scores.append(-2.0) 
            continue
            
        local_scope = {}
        try:
            exec(function, globals(), local_scope)
            new_strategy = local_scope.get("vc_strategy")
        except Exception as e:
            scores.append(-1.0) 
            continue
            
        if not callable(new_strategy):
            scores.append(-1.0)
            continue
            
        try:
            res = env.reset()
            done = False
            
            step_count = 0
            while not done:
                # Pass state to the dynamically generated function
                action_dict = new_strategy(res.model_dump())
                if not isinstance(action_dict, dict):
                    action_dict = {"action_type": "wait", "parameters": {}}
                    
                action = VcGeminiV0Action(**action_dict)
                res = env.step(action)
                done = getattr(res, "done", False)
                step_count += 1
            
            final_reward = float(res.reward or 0.0)
            scores.append(final_reward)
            print(f"✅ Simulation Successfully Reached Q4 (Takes {step_count} steps) | Final Reward: {final_reward}")
                
        except Exception as e:
            print(f"Crash during rollout: {e}")
            scores.append(-3.0)
            
    return scores

if __name__ == "__main__":
    # Create a dummy payload mimicking LLaMA generation
    mock_llm_generation = [[{"content": '''```python
def vc_strategy(observation):
    return {"action_type": "wait", "parameters": {}}
```'''}]]
    
    print("Testing GRPO Reward Hook with Dummy Code...")
    scores = strategy_succeeds(mock_llm_generation)
    print("Resulting Scores:", scores)
