"""Step 1: turn a sentence into a vector (note 04, section 1)."""
import ollama  # Python client; the Ollama app must be running to do the work

text = "Parental leave entitlement"

# An embedding model returns numbers that represent meaning; it can't chat.
# Documents and queries must use the SAME model, or vectors aren't comparable.
# "embeddings" holds one vector per input; we sent one text, so take [0].
vector = ollama.embed(model="nomic-embed-text", input=text)["embeddings"][0]

print("Text:           ", text)
# Fixed length for this model (768), however long the text is (within its input limit).
print("Vector length:  ", len(vector))
# Single numbers mean nothing readable; vectors are useful when compared (step 2).
print("First 8 numbers:", [round(x, 3) for x in vector[:8]])
