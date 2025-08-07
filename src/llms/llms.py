import logging
log = logging.getLogger(__name__)

from openai import OpenAI
from src.utils.files import load_txt_file

import time


chat_defaults = dict(
    temperature=0.15,
    max_tokens=800,
    top_p=0.9,
    stream=False
)


def call_llm(client, system_prompt, user_prompt, chat_params=chat_defaults):
    """Call the OpenAI LLM with the provided system and user prompts."""

    start_time = time.time()

    # Prepare the messages for chat completion
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]

    # Get the model ID
    model = client.models.list().data[0].id

    # Make the request to the LLM
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        **chat_params
    )

    # Return the generated text from the assistant's reply
    return {
        "response_content": response.choices[0].message.content.strip(),
        "response_time": time.time() - start_time,
    }



class LLM:
    def __init__(self, 
                 base_url: str = "https://localhost:8080/v1/",
                 api_key: str = "HF_xxxx",
                 chat_params: dict = chat_defaults,
                 system_prompt: str = "You are a helpful assistant.",
                 user_prompt_template: str = "{}",
                 **kwargs):
        """Initialize the LLM with the OpenAI client and prompts."""
        
        log.info("Initializing LLM...")
        log.info(f"Using OpenAI base URL: {base_url}")
        log.info(f"Using API key: {api_key[:3]}...{api_key[-4:]}")

        # Initialize the OpenAI client with the provided base URL and API key
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model_id = self.client.models.list().data[0].id
        self.chat_params = chat_params

        log.info(f"Using OpenAI base URL: {base_url}")
        log.info(f"Using model ID: {self.model_id}")

        # Load prompts
        self.system_prompt = load_txt_file(system_prompt)
        self.user_prompt_template = user_prompt_template
        self.cfg = {
            "__class__": self.__class__.__module__ + "." + self.__class__.__name__,
            "base_url": base_url,
            "system_prompt": system_prompt,
            "user_prompt_template": user_prompt_template,
            "model_id": self.model_id,
        }

        log.info("LLM initialized successfully.")
        log.info(f"LLM configuration: {self.cfg}")


    def generate(self, text: str) -> str:
        
        # Implement the logic to call the LLM API and get a response
        user_prompt = self.user_prompt_template.format(text)
        
        return call_llm(self.client, self.system_prompt, user_prompt, self.chat_params)