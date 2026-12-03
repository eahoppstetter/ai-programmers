from openai import OpenAI
import faiss
import numpy 

# Example documents about movies
texts = [
    "The Godfather is a classic mafia crime drama",
    "Inception explores dreams within dreams",
    "The Shawshank Redemption is a story about hope and friendship",
]

def get_embedding(text):
    client = OpenAI()
    response = client.embeddings.create(
    model="text-embedding-3-small",
    input=text
    )
    print(f"Embedding for '{text}': {response.data[0].embedding[:5]}...")  # Print first 5 dimensions for brevity
    return response.data[0].embedding

embeddings = []
for text in texts:
    embedding = get_embedding(text)
    embeddings.append(embedding)


dimension = len(embeddings[0])
index = faiss.IndexFlatL2(dimension)

index.add(numpy.array(embeddings, dtype='float32'))

query = 'Tell me about a prison movie'

query_embedding = get_embedding(query)
distances, indicies = index.search(numpy.array([query_embedding], dtype='float32'), 3)

min_distance_index = numpy.argmin(distances)
best_match_index = indicies[0][min_distance_index]
print(f"Best Match: {texts[best_match_index]} with Distance: {distances[0][min_distance_index]:.4f}")

