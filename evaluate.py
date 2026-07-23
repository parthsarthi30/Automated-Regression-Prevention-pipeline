import os
import json
import sys
from dotenv import load_dotenv
from openai import AzureOpenAI
from azure.ai.evaluation import GroundednessEvaluator, RelevanceEvaluator

THRESHOLD = 4.0

load_dotenv()

azure_endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
azure_api_key = os.getenv("AZURE_OPENAI_API_KEY")
azure_deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT")
azure_api_version = os.getenv("AZURE_OPENAI_API_VERSION")

model_config = {
    "azure_endpoint": azure_endpoint,
    "api_key": azure_api_key,
    "azure_deployment": azure_deployment,
    "api_version": azure_api_version,
}

# print(model_config)

client = AzureOpenAI(
    azure_endpoint=model_config["azure_endpoint"],
    api_key=model_config["api_key"],
    api_version=model_config["api_version"],
)

with open("test_dataset.json", "r", encoding="utf-8") as f:
    dataset = json.load(f)

# print(len(dataset))
# print(dataset[0])


def get_response(question, context):
    completion = client.chat.completions.create(
        model=model_config["azure_deployment"],
        messages=[
            {
                "role": "system",
                "content": "Answer the question using only the provided context. Do not use outside knowledge. If the answer is not in the context, say so clearly.",
            },
            {"role": "user", "content": f"Context: {context}\n\nQuestion: {question}"},
        ],
    )
    return completion.choices[0].message.content


# test_response = get_response(dataset[0]["question"], dataset[0]["context"])
# print(test_response)

groundedness_eval = GroundednessEvaluator(
    model_config=model_config, is_reasoning_model=True
)
relevance_eval = RelevanceEvaluator(model_config=model_config, is_reasoning_model=True)

# question = dataset[0]["question"]
# context = dataset[0]["context"]
# response = get_response(question, context)

results = []

for row in dataset:
    question = row["question"]
    context = row["context"]

    response = get_response(question, context)

    groundedness_result = groundedness_eval(
        query=question, context=context, response=response
    )
    relevance_result = relevance_eval(query=question, response=response)

    results.append(
        {
            "question": question,
            "response": response,
            "expected_answer": row["answer"],
            "groundedness_score": groundedness_result["groundedness"],
            "groundedness_reason": groundedness_result["groundedness_reason"],
            "relevance_score": relevance_result["relevance"],
            "relevance_reason": relevance_result["relevance_reason"],
        }
    )

    print(f"Done: {question}")

# groundedness_result = groundedness_eval(
#     query=question, context=context, response=response
# )
# relevance_result = relevance_eval(query=question, response=response)

# print("Groundedness:", groundedness_result)
# print("Relevance:", relevance_result)

# for r in results:
#     print(f"\nQ: {r['question']}")
#     print(
#         f"Groundedness: {r['groundedness_score']} | Relevance: {r['relevance_score']}"
#     )

print(f"\n{'Question':<50} {'Groundedness':<15} {'Relevance':<10}")
print("-" * 75)

for r in results:
    question_short = (
        r["question"][:47] + "..." if len(r["question"]) > 47 else r["question"]
    )
    print(
        f"{question_short:<50} {r['groundedness_score']:<15} {r['relevance_score']:<10}"
    )


failures = [
    r
    for r in results
    if r["groundedness_score"] < THRESHOLD or r["relevance_score"] < THRESHOLD
]

if failures:
    print(f"\n{len(failures)} case(s) failed the threshold of {THRESHOLD}:")
    for f in failures:
        print(
            f"  - {f['question']} (Groundedness: {f['groundedness_score']}, Relevance: {f['relevance_score']})"
        )
    sys.exit(1)
else:
    print(f"\nAll {len(results)} cases passed the threshold of {THRESHOLD}.")
