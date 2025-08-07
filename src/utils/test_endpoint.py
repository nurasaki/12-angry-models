import logging
import os
import json
from openai import OpenAI
from openai import APIConnectionError


import rootutils
rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.utils.llms import call_llm

from termcolor import cprint


logging.basicConfig(level=logging.INFO, format='[%(asctime)s][%(name)s][%(levelname)s] - %(message)s')
log = logging.getLogger(__name__)


endpoints = {
    "hf-salamandra-7b-instruct-hsx":      "https://vartdotggyhtsrsu.us-east-1.aws.endpoints.huggingface.cloud/v1/",
    "hf-salamandra-7b-instruct-tools-v3": "https://hcf8tvnxrikim8ki.us-east-1.aws.endpoints.huggingface.cloud/v1/",
    "ollama":                             "http://localhost:11434/v1/",
    "vllm":                               "http://localhost:8080/v1/"

}



if __name__ == "__main__":
    
    log.info("Starting test endpoint...")
    endpoint_name = "ollama"
    endpoint_name = "hf-salamandra-7b-instruct-hsx"
    endpoint_name = "hf-salamandra-7b-instruct-tools-v3"
    
    base_url = endpoints.get(endpoint_name)
    log.info(f"Using OpenAI base URL: {base_url}")

    
    # An error occurred: Error code: 422 - {'error': 'Input validation error: `inputs` tokens + `max_new_tokens` must be <= 8001. Given: 27897 `inputs` tokens and 800 `max_new_tokens`', 'error_type': 'validation'}
    # An error occurred: Error code: 422 - {'error': 'Input validation error: `inputs` tokens + `max_new_tokens` must be <= 8001. Given: 27871 `inputs` tokens and 800 `max_new_tokens`', 'error_type': 'validation'}
    # An error occurred: Error code: 400 - {'object': 'error', 'message': "This model's maximum context length is 8196 tokens. However, you requested 28684 tokens (27884 in the messages, 800 in the completion). Please reduce the length of the messages or completion. None", 'type': 'BadRequestError', 'param': None, 'code': 400}
    system_prompt = "You are a helpful assistant. Do not include any thinking process or internal monologue like <think>...</think>. Just give the final answer."
    system_prompt = "You are a helpful assistant."
    user_prompt = "What is the capital of France?"
    
    # from src.utils.files import load_txt_file
    # txt_path = "data/wiki_00.txt"
    # user_prompt = f"Summarize this document:\n{load_txt_file(txt_path)}"
    # > wc data/wiki_00.txt  # =>      530   17738  110879 data/wiki_00.txt
    

    # system_prompt = ""
    # user_prompt = "Hola hola hola\n" * 10000    # (70008 in the messages, 800 in the completion)
    # user_prompt = "Hola hola\n" * 10000         # (50008 in the messages, 800 in the completion)
    # user_prompt = "hola hola\n" * 10000         # (40008 in the messages, 800 in the completion)
    # user_prompt = "hola hola " * 10000          # (40008 in the messages, 800 in the completion)
    # user_prompt = "hola " * 10000               # (20008 in the messages, 800 in the completion)
    # user_prompt = "hola Hola " * 10000          # (30008 in the messages, 800 in the completion)
    # user_prompt = "Hola " * 10000               # (10010 in the messages, 800 in the completion)
    # user_prompt = "difícil " * 10000            # (10011 in the messages, 800 in the completion)
    # user_prompt = "orangutan " * 10000          # (30009 in the messages, 800 in the completion)


    try:
        
        log.info(f"Using OpenAI base URL: {base_url}")

        # Load OpenAI client
        # ======================================================================
        api_key = os.getenv("HF_TOKEN", "HF_xxxx")
        client = OpenAI(base_url=base_url, api_key=api_key)
        log.info("OpenAI client loaded successfully.")
        
        
        # ----------------------------------------------------------------------
        # Available models
        # ----------------------------------------------------------------------
        for model in client.models.list().data:
            cprint(model, "yellow")
        # ----------------------------------------------------------------------


        # Get the first model ID
        # ======================================================================
        model_id = client.models.list().data[0].id
        log.info(f"Using model ID: {model_id}")

        chat_params = {
            "max_tokens": 800,
            "temperature": 0.15,
            "top_p": 0.9,
            "stream": False
        }


        # ======================================================================
        log.info("Calling LLM with test prompts...")
        response = call_llm(client, system_prompt, user_prompt, chat_params)
        response["model_id"] = model_id
        
        cprint(f"Response from LLM:", "green")
        cprint(f"Query: {user_prompt}", "yellow")
        cprint(json.dumps(response, indent=2), "yellow")
        
        log.info("LLM call completed.")
    
    
    except APIConnectionError as e:
        log.error(f"API connection error: {e}")
    
    
    except Exception as e:
        log.error(f"An error occurred: {e}")






# >>> client.models.list().data
# ==> endpoint_name = "hf-salamandra-7b-instruct-tools-v3" (2 models)
# Model(id='tgi', created=1754379559, object='model', owned_by='vllm', root='BSC-LT/salamandra-7b-instruct-tools', parent=None, max_model_len=8196, permission=[{'id': 'modelperm-cc71038340774477993f099a7e2b15ea', 'object': 'model_permission', 'created': 1754379559, 'allow_create_engine': False, 'allow_sampling': True, 'allow_logprobs': True, 'allow_search_indices': False, 'allow_view': True, 'allow_fine_tuning': False, 'organization': '*', 'group': None, 'is_blocking': False}])
# Model(id='BSC-LT/salamandra-7b-instruct-tools', created=1754379559, object='model', owned_by='vllm', root='BSC-LT/salamandra-7b-instruct-tools', parent=None, max_model_len=8196, permission=[{'id': 'modelperm-68b9d0aa96944a5fb49722322be76034', 'object': 'model_permission', 'created': 1754379559, 'allow_create_engine': False, 'allow_sampling': True, 'allow_logprobs': True, 'allow_search_indices': False, 'allow_view': True, 'allow_fine_tuning': False, 'organization': '*', 'group': None, 'is_blocking': False}])

# ==> endpoint_name = "hf-salamandra-7b-instruct-hsx" (1 model)
# Model(id='/repository', created=0, object='model', owned_by='/repository')



# ==> endpoint_name = "ollama"
# Model(id='qwen3:0.6b', created=1754380227, object='model', owned_by='library')
# Model(id='llama3.2:1b', created=1754380004, object='model', owned_by='library')

