# ===============================
# Granite + HF API Integration
# ===============================

import os
import requests
from dotenv import load_dotenv
from transformers import AutoTokenizer, AutoModelForCausalLM

# -------------------------------
# Load environment variables
# -------------------------------
load_dotenv()
API_TOKEN = os.getenv("HF_API_TOKEN")

# -------------------------------
# Local model (Granite)
# -------------------------------
def local_chat(user_input):
    try:
        model_name = "ibm-granite/granite-3.1-1b-a400m-instruct"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name)

        messages = [{"role": "user", "content": user_input}]

        inputs = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(model.device)

        outputs = model.generate(**inputs, max_new_tokens=100)
        reply = tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:])
        return reply.strip()
    except Exception as e:
        return f"[Local Error] {str(e)}"

# -------------------------------
# Remote model (HF Inference API)
# -------------------------------
MODEL_URL = "https://api-inference.huggingface.co/models/bigscience/bloomz-560m"
headers = {"Authorization": f"Bearer {API_TOKEN}"}

def remote_chat(user_input):
    try:
        payload = {"inputs": user_input, "parameters": {"max_new_tokens": 100}}
        response = requests.post(MODEL_URL, headers=headers, json=payload)

        if response.status_code != 200:
            return f"[API Error {response.status_code}] {response.text}"

        output = response.json()
        if isinstance(output, list) and "generated_text" in output[0]:
            return output[0]["generated_text"]
        return str(output)
    except Exception as e:
        return f"[Remote Error] {str(e)}"

# -------------------------------
# Unified function
# -------------------------------
def get_response(user_input, use_local=True):
    if use_local:
        return local_chat(user_input)
    else:
        return remote_chat(user_input)

# -------------------------------
# Example usage
# -------------------------------
if __name__ == "__main__":
    user_msg = "Who are you?"

    print(">>> Local Granite Model:")
    print(get_response(user_msg, use_local=True))

    print("\n>>> Remote Hugging Face API:")
    print(get_response(user_msg, use_local=False))
