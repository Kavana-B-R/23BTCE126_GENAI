import requests

# OpenRouter API key
OPENROUTER_API_KEY = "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"

# OpenRouter endpoint
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


# Function to send prompt to OpenRouter
def generate_response(prompt):

    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json"
    }

    data = {
        "model": "meta-llama/llama-3-8b-instruct",
        "messages": [
            {"role": "user", "content": prompt}
        ]
    }

    response = requests.post(OPENROUTER_URL, headers=headers, json=data)

    result = response.json()

    if "choices" not in result:
        print("API Error:", result)
        return "Error generating response."

    return result["choices"][0]["message"]["content"]


# Zero Shot Prompting
def zero_shot_prompt():

    print("\nZERO SHOT PROMPTING")

    prompt = "Classify the sentiment of the sentence as Positive or Negative: The product quality is amazing and I love it."

    response = generate_response(prompt)

    print("Prompt:", prompt)
    print("Response:", response)


# One Shot Prompting
def one_shot_prompt():

    print("\nONE SHOT PROMPTING")

    prompt = """
Example:
Sentence: I love this phone
Sentiment: Positive

Now classify:
Sentence: This laptop is very slow
Sentiment:
"""

    response = generate_response(prompt)

    print("Prompt:", prompt)
    print("Response:", response)


# Few Shot Prompting
def few_shot_prompt():

    print("\nFEW SHOT PROMPTING")

    prompt = """
Sentence: I love this product
Sentiment: Positive
Sentence: This service is terrible
Sentiment: Negative
Sentence: The experience was wonderful
Sentiment: Positive

Now classify:
Sentence: The food was awful
Sentiment:
"""

    response = generate_response(prompt)

    print("Prompt:", prompt)
    print("Response:", response)


# Main
def main():

    print("PROMPT ENGINEERING APPLICATION USING OPENROUTER")

    zero_shot_prompt()
    one_shot_prompt()
    few_shot_prompt()


if __name__ == "__main__":
    main()