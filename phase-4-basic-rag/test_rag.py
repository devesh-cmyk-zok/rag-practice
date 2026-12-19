
from generate_answer import generate_answer


test_cases = [
    {
        "name": "Relevant Question",
        "question": "How does semantic retrieval find relevant document chunks?"
    },
    {
        "name": "Irrelevant Question",
        "question": "How does photosynthesis work?"
    },
    {
        "name": "Unanswerable Question",
        "question": "Who invented RAG?"
    }
]


for test in test_cases:
    print("\n" + "=" * 60)
    print(test["name"])
    print("=" * 60)

    result = generate_answer(test["question"], top_k=3)

    print("\nQUESTION:")
    print(test["question"])

    print("\nANSWER:")
    print(result["answer"])

    print("\nSOURCES:")

    if result["sources"]:
        for source in result["sources"]:
            print(
                f'{source["citation"]} '
                f'{source["source"]} — Page {source["page"]}'
            )
    else:
        print("No sources cited.")
