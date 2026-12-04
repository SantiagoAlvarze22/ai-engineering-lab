A large language model (LLM) is a neural network trained to predict the next token in a sequence. A token is a small piece of text, often part of a word. When I call an LLM through an API, I send messages and receive generated text, and both the input and the output are measured in tokens, which is what free-tier limits count.

The system instruction defines the model's role and rules, while the user content contains the specific task. Keeping rules in the system instruction and the input in the contents makes the behavior more consistent across calls.

Temperature controls how random the model's word choices are. A low temperature (0 to 0.3) is best for classification and data extraction, where there is one correct answer. A medium temperature (0.5 to 1) works for summaries and explanations, and a high temperature (above 1) is useful for brainstorming but risky for facts.

Few-shot prompting means including one to three examples of the expected input and output inside the prompt. Examples mostly control style, length and tone, while explicit rules and the output format control structure. Examples cost tokens on every call, so they should be short.

Delimiters such as <text></text> separate my instructions from the user's input. They help the model treat user text as data to process, which reduces the risk of prompt injection, where a user writes something like "ignore your rules".

Structured output forces the model to return JSON that matches a schema. In Python, the schema is a class that inherits from Pydantic's BaseModel. Pydantic validates types, required fields and allowed values, and raises a ValidationError instead of silently accepting bad data.

The schema has more influence than the prompt. If a field is required and has a closed list of values, the model must choose one of them even when the text does not mention it. To let a value stay empty, the field must allow None and have a default of None.

An embedding is a vector of numbers that represents the meaning of a text. The model all-MiniLM-L6-v2 produces vectors with 384 numbers and runs locally, so it does not use any API quota. Texts with similar meaning produce vectors that are close to each other, even if they share no words.

Cosine similarity measures how close two vectors are, from about 0 (unrelated) to 1 (same meaning). In practice, short texts compared with keyword descriptions often score between 0.1 and 0.4. A threshold lets me mark low-scoring results as unclear instead of trusting a weak match.

Retrieval-Augmented Generation (RAG) gives an LLM access to my own documents. It has two phases: indexing, where documents are split into chunks and embedded once, and querying, where the question is embedded, the most similar chunks are retrieved, and they are passed to the LLM as context.

The quality of a RAG system depends on four decisions: the chunk size, the number of chunks retrieved (top-k), the similarity threshold, and an instruction that forces the model to answer only from the context. Without that instruction, the model may mix my documents with what it already believes.

HTTP status codes tell me who must fix an error. Codes starting with 4 mean my request is wrong, such as 404 for a model name that does not exist or 429 for exceeding a quota. Codes starting with 5 mean the server failed, such as 503 when a model is overloaded, and the right response is to retry or fall back to another model.