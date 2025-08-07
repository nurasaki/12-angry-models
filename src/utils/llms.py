import time


chat_defaults = dict(
    temperature=0.15,
    max_tokens=800,
    top_p=0.9,
    stream=False
)



def call_llm(client, system_prompt, user_prompt, chat_params=chat_defaults):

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
