from retrieval import retrieve, rerank
from generate import generate_answer

def main():
    print("AI Research Copilot (Local) Ready\n")

    while True:
        query = input("Ask: ")

        docs = retrieve(query)
        docs = rerank(query, docs)[:3]

        answer = generate_answer(query, docs)

        print("\n Answer:\n")
        print(answer)

        print("\n Sources:")
        for d in docs:
            print("-", d["source"])


if __name__ == "__main__":
    main()