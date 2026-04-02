import gensim.downloader as api
import random
import requests

# -------------------------------
# OpenRouter API Configuration
# -------------------------------

OPENROUTER_API_KEY = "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"

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


# -------------------------------
# Load Word Embedding Model
# -------------------------------

print("Loading word vectors...")

word_vectors = api.load("glove-wiki-gigaword-50")

print("Word vectors loaded.\n")


# -------------------------------
# Get Similar Words
# -------------------------------

def get_similar_words(word, top_n=3):
    """Retrieve similar words using word embeddings"""

    try:
        similar_words = word_vectors.most_similar(word, topn=top_n)

        return [w[0] for w in similar_words]

    except KeyError:

        return []


# -------------------------------
# Enrich Prompt
# -------------------------------

def enrich_prompt(prompt):

    words = prompt.split()

    enriched_words = []

    for word in words:

        similar_words = get_similar_words(word)

        if similar_words:

            enriched_words.append(random.choice(similar_words))

        else:

            enriched_words.append(word)

    return " ".join(enriched_words)


# -------------------------------
# Generate AI Response
# -------------------------------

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
        print("API returned error:")
        print(result)
        return "Error generating AI response."

    return result["choices"][0]["message"]["content"]


# -------------------------------
# Main Program
# -------------------------------

original_prompt = "Write a short story about a brave warrior fighting a dragon."

print("Original Prompt:")
print(original_prompt)

print("\nEnriching prompt...")

enriched_prompt = enrich_prompt(original_prompt)

print("\nEnriched Prompt:")
print(enriched_prompt)

print("\nGenerating AI responses...\n")

original_response = generate_response(original_prompt)

enriched_response = generate_response(enriched_prompt)


# -------------------------------
# Display Results
# -------------------------------

print("Response for Original Prompt:\n")
print(original_response)

print("\nResponse for Enriched Prompt:\n")
print(enriched_response)